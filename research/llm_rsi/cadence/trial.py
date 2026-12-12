"""Seven independent count experiments. The analytic forecast predates all seven."""

import argparse
import json
from math import log, sqrt
from pathlib import Path

import numpy as np

from ..policy import rng
from ..records import load, save, sha, write
from .finite import CASES, UNITS, schedule

HERE = Path(__file__).resolve().parent
FORECAST = HERE/"forecast.json"
RECORD = HERE/"trial.json"
RAW = HERE/"artifacts"/"c9"/"counts.npz"
TAG, TRIALS, BLOCK = "c9-scalar", 2**18, 4096


def follow(steps, n, *, stream=None, counts=None):
    """Integer path recurrences, with optional binomial draws at each visit."""
    if (stream is None) == (counts is None):
        raise ValueError("choose simulation or reconstruction")
    generate = counts is None
    if generate:
        counts = np.empty((n, len(steps), 2), np.uint8)
    if counts.shape != (n, len(steps), 2) or counts.dtype != np.uint8:
        raise ValueError("count storage")
    num = np.ones(n, np.int64)
    den = 8*num
    upper = 8
    for t, (size, c) in enumerate(steps, start=1):
        base, weight = t*size*c.denominator, c.numerator
        upper *= base+weight*size
        if upper*20 >= 2**63:
            raise OverflowError("integer state budget")
        if generate:
            p = num/den
            z = .2+.05*p
            k = stream.binomial(size, 1-(1-z)**8)
            u = stream.binomial(k, .25*p/z)
            counts[:, t-1, 0] = k
            counts[:, t-1, 1] = u
        else:
            k, u = counts[:, t-1].astype(np.int64).T
        if np.any((k > size) | (u > k)):
            raise ValueError("impossible counts")
        num, den = base*num+weight*u*den, den*(base+weight*k)
    return counts, num, den


def simulate():
    paths = {}
    for case in CASES:
        stream = rng(TAG, *case)
        steps = schedule(*case)
        paths["_".join(case)] = np.concatenate([follow(steps, BLOCK, stream=stream)[0]
                                                for _ in range(TRIALS//BLOCK)])
    return paths


def stats(num, den, interval, *, extra=0.):
    n = len(num)
    values = {"mean": float(np.mean(num/den)), "low": float(np.mean(20*num < den))}
    tolerance = sqrt(log(28/.01)/(2*n))+extra
    distance = {k: max(0., interval[k][0]/UNITS-x, x-interval[k][1]/UNITS)
                for k, x in values.items()}
    return {**values, "n": n, "distance": distance, "tolerance": tolerance,
            "pass": max(distance.values()) <= tolerance}


def summarize(rows, forecast):
    diff = sum((rows["equal_"+o]["low"]-rows["weight_"+o]["low"])/2 for o in ("small", "large"))
    return {"cells": rows, "low_difference": diff,
            "pass": forecast["precision_pass"] and forecast["margin_pass"]
                    and all(r["pass"] for r in rows.values())}


def analyze(trace):
    forecast = load(FORECAST)
    if set(trace) != forecast["intervals"].keys() or forecast["units"] != UNITS:
        raise ValueError("forecast scope")
    rows = {}
    for case in CASES:
        name = "_".join(case)
        _, num, den = follow(schedule(*case), TRIALS, counts=trace[name])
        rows[name] = stats(num, den, forecast["intervals"][name])
    return {**summarize(rows, forecast), "tag": TAG, "rng": "PCG64", "block": BLOCK,
            "forecast_sha256": sha(FORECAST), "trace_sha256": sha(RAW),
            "source_sha256": sha(Path(__file__))}


def check():
    expected = simulate()
    with np.load(RAW, allow_pickle=False) as f:
        if set(f) != expected.keys() or any(not np.array_equal(f[k], v) for k, v in expected.items()):
            raise ValueError("scalar stream replay mismatch")
        result = analyze(f)
    if result != load(RECORD):
        raise ValueError("scalar evidence mismatch")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("record", "reproduce"))
    if cli.parse_args().mode == "record":
        RAW.parent.mkdir(exist_ok=True, parents=True)
        save(RAW, **simulate())
        with np.load(RAW, allow_pickle=False) as data:
            write(RECORD, analyze(data))
    print(json.dumps(check(), indent=2, sort_keys=True))
