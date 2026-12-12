"""Seven visits. Record the first admission, reusing prefixes only between widths."""

import argparse
import json
from math import log, sqrt
from pathlib import Path

import numpy as np

from ..policy import rng
from ..records import load, save, sha, write
from .certificate import P, ROBUST, VISITS, WIDTHS, first_change

HERE = Path(__file__).resolve().parent
RAW = HERE/"artifacts"/"c6"/"first_change.npz"
RECORD = HERE/"first_change.json"
TAG = "c6-first-change"
TRIALS, BLOCK = 2**21, 4096


def simulate(trials=TRIALS):
    """First pass location, one-based and negative for a wrong pass. Zero denotes no pass."""
    stream = rng(TAG)
    result = np.zeros(trials, np.int16)
    correct = float(P*ROBUST.a)
    passed = float(P*ROBUST.a+(1-P)*ROBUST.f)
    for i in range(0, trials, BLOCK):
        size = min(BLOCK, trials-i)
        draws = stream.random((size, VISITS*max(WIDTHS)))
        first = (draws < passed).argmax(-1)
        mark = draws[np.arange(size), first]
        sign = np.where(mark < correct, 1, np.where(mark < passed, -1, 0))
        result[i:i+size] = (first+1)*sign
    return result


def analyze(trace):
    if trace.dtype != np.int16 or trace.shape != (TRIALS,) or np.any(np.abs(trace.astype(int)) > max(WIDTHS)*VISITS):
        raise ValueError("wrong trace size, type or location")
    tol = sqrt(log(2*len(WIDTHS)/.01)/(2*TRIALS))
    checks = []
    for n in WIDTHS:
        hits = int(((trace < 0) & (trace >= -n*VISITS)).sum())
        expected, observed = float(first_change(n)), hits/TRIALS
        ok = abs(expected-observed) <= tol and (expected-.5)*(observed-.5) > 0
        checks.append({"n": n, "wrong_first": hits, "expected": expected, "observed": observed, "pass": ok})
    return {"checks": checks, "trials": TRIALS, "tolerance": tol, "tag": TAG,
            "rng": "research.llm_rsi.policy.rng/PCG64", "block": BLOCK,
            "pass": all(c["pass"] for c in checks)}


def check():
    evidence = load(RECORD)
    with np.load(RAW, allow_pickle=False) as raw:
        trace = raw["signed_first"]
    if evidence != {**analyze(trace), "trace_sha256": sha(RAW), "source_sha256": sha(Path(__file__))}:
        raise ValueError("first-change evidence mismatch")
    return evidence


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("record", "reproduce"))
    mode = cli.parse_args().mode
    trace = simulate()
    if mode == "record":
        RAW.parent.mkdir(parents=True, exist_ok=True)
        save(RAW, signed_first=trace)
        write(RECORD, {**analyze(trace), "trace_sha256": sha(RAW), "source_sha256": sha(Path(__file__))})
    else:
        with np.load(RAW, allow_pickle=False) as raw:
            if not np.array_equal(raw["signed_first"], trace):
                raise ArithmeticError("first-change replay failed")
    print(json.dumps(check(), indent=2))
