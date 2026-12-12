"""Five-visit paired paths, retaining signed first-pass positions, positive for valid."""

import argparse
import json
from math import log, sqrt
from pathlib import Path

import numpy as np

from ..policy import rng
from ..records import load, save, sha, write
from .law import A, C, FP, H, N, P, two_errors

HERE = Path(__file__).resolve().parent
RAW = HERE/"artifacts"/"c7"/"two_errors.npz"
RECORD = HERE/"two_errors.json"
TAG = "c7-two-errors"
TRIALS, BLOCK = 2**20, 4096


def simulate(trials=TRIALS):
    """The two channels share the proposal and acceptance uniforms at every visit."""
    stream = rng(TAG)
    traces = np.zeros((trials, 2, H), dtype=np.int8)
    for start in range(0, trials, BLOCK):
        m = min(trials-start, BLOCK)
        p = np.full((m, 2), float(P))
        hot = np.full(m, float((1-P)/8))
        for t in range(1, H+1):
            draw, coin = stream.random((2, m, N))
            is_valid = draw[:, None] < p[..., None]
            exposed = (draw >= p[:, :1]) & (draw < p[:, :1]+hot[:, None])
            bad = np.empty((m, 2, N))
            bad[:, 0] = float(8*FP)*exposed
            bad[:, 1] = float(FP)
            passes = coin[:, None] < np.where(is_valid, float(A), bad)
            first = passes.argmax(-1)
            kept = passes.any(-1)
            correct = kept & np.take_along_axis(is_valid, first[..., None], axis=2)[..., 0]
            traces[start:start+m, :, t-1] = np.where(correct, first+1, np.where(kept, -first-1, 0))
            hot = (t*hot+C*(kept[:, 0] & ~correct[:, 0]))/(t+C*kept[:, 0])
            p = (t*p+C*correct)/(t+C*kept)
    return traces


def analyze(trace):
    if trace.shape != (TRIALS, 2, H) or trace.dtype != np.int8 or np.any((trace > N) | (trace < -N)):
        raise ValueError("invalid admissions")
    first_two = np.cumsum(trace != 0, axis=-1) <= 2
    hits = (((trace < 0) & first_two).sum(-1) == 2)
    tol = sqrt(log(4/.01)/(2*TRIALS))
    rows = {}
    for i, arm in enumerate(("fixed", "rotate")):
        obs = float(hits[:, i].mean())
        exp = float(two_errors(i == 0))
        rows[arm] = dict(observed=obs, expected=exp, hits=int(hits[:, i].sum()), passed=abs(obs-exp) <= tol)
    ratio = rows["fixed"]["observed"]/rows["rotate"]["observed"] if rows["rotate"]["hits"] else None
    return {"trials": TRIALS, "block": BLOCK, "tag": TAG, "rng": "PCG64", "tolerance": tol,
            "arms": rows, "both": int(hits.all(-1).sum()), "ratio": ratio,
            "pass": all(row["passed"] for row in rows.values()) and ratio is not None and ratio > 5}


def check():
    record = load(RECORD)
    with np.load(RAW, allow_pickle=False) as raw:
        trace = raw["admissions"]
    if record != {**analyze(trace), "trace_sha256": sha(RAW), "source_sha256": sha(Path(__file__))}:
        raise ValueError("trial evidence mismatch")
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("record", "reproduce"))
    mode = cli.parse_args().mode
    trace = simulate()
    if mode == "record":
        RAW.parent.mkdir(exist_ok=True, parents=True)
        save(RAW, admissions=trace)
        write(RECORD, {**analyze(trace), "trace_sha256": sha(RAW), "source_sha256": sha(Path(__file__))})
    else:
        with np.load(RAW, allow_pickle=False) as raw:
            if not np.array_equal(raw["admissions"], trace):
                raise ValueError("clean replay failed")
    print(json.dumps(check(), indent=2))
