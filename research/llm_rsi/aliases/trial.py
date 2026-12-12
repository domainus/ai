"""Record five chronological alias bits on paired streams. No neural evidence is used."""

import argparse
from fractions import Fraction as F
import json
from math import log, sqrt
from pathlib import Path

import numpy as np

from ..policy import rng
from ..records import load, save, sha, write
from .law import C, HORIZON, SEED_TAG, predicted, word

HERE = Path(__file__).resolve().parent
RAW = HERE/"artifacts"/"c8"/"words.npz"
RECORD = HERE/"trial.json"
TRIALS = 2**20


def simulate(trials=TRIALS):
    uniforms = rng(SEED_TAG).random((trials, HORIZON))
    trace = np.zeros((trials, len(C)), dtype=np.uint8)
    for col, c in enumerate(C):
        w = np.full(trials, .5)
        for j in range(HORIZON):
            bit = uniforms[:, j] < w
            trace[:, col] |= bit.astype(np.uint8) << j
            w = ((j+1)*w+c*bit)/(j+1+c)
    return trace


def analyze(trace):
    if trace.dtype != np.uint8 or trace.shape != (TRIALS, 2) or np.any(trace >= 2**HORIZON):
        raise ValueError("invalid alias trial")
    tol = sqrt(log(8/.01)/(2*TRIALS))
    arms = {}
    for col, c in enumerate(C):
        expected = predicted(c)
        counts = np.bincount(trace[:, col], minlength=2**HORIZON)
        observed = [F(0), F(int(counts[0]+counts[-1]), TRIALS)]
        tests = []
        for code, n in enumerate(counts.tolist()):
            chance, value = word(code, c)
            observed[0] += F(n, TRIALS)*value
            mu = TRIALS*chance
            deviation = abs(n-mu)
            tests.append(deviation**2 <= 20*(mu+deviation/3))
        success = all(tests) and all(abs(x-y) < tol for x, y in zip(expected, observed))
        arms[str(c)] = {"counts": counts.tolist(), "bins_passed": sum(tests), "pass": success,
                        "observed_H": float(observed[0]), "expected_H": float(expected[0]),
                        "observed_same": float(observed[1]), "expected_same": float(expected[1])}
    return {"pass": all(d["pass"] for d in arms.values()), "arms": arms, "trials": TRIALS,
            "tag": SEED_TAG, "rng": "PCG64", "tolerance": tol}


def check():
    record = load(RECORD)
    with np.load(RAW, allow_pickle=False) as raw:
        trace = raw["paths"]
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
        save(RAW, paths=trace)
        write(RECORD, {**analyze(trace), "trace_sha256": sha(RAW), "source_sha256": sha(Path(__file__))})
    else:
        with np.load(RAW, allow_pickle=False) as raw:
            if not np.array_equal(raw["paths"], trace):
                raise ValueError("trial replay failed")
    print(json.dumps(check(), indent=2))
