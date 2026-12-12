"""Conditional noise experiment on frozen all-error neural slates. No oracle calls."""

from fractions import Fraction
from math import log, sqrt

import numpy as np

from ..policy import rng
from ..records import save, write
from .design import INITIAL_COUNT, SEEDS
from .law import SHARED, TIE, make_channel
from .panels import admit, draw, raw_grades, replicate

TRIALS = 2**20
BLOCK = 2048
CASES = (("shared5", 4), ("shared5", 5), ("shared5", 50), ("robust25", 50))


def all_wrong(folder):
    ids, groups = [], []
    for s in SEEDS:
        with np.load(folder/str(s)/"initial.npz", allow_pickle=False) as z:
            good = z["valid"][:, :, 0].reshape(63, 2, 64)
        for i, j in zip(*np.where(~good.any(-1))):
            ids.append((s, i, j))
            groups.append(good[i, j])
    return np.array(ids, dtype=int).reshape(-1, 3), np.array(groups, bool).reshape(-1, 64)


def block(valid, stream):
    """Store 25 middle flags, three copy flags and tie outcome, sufficient for all four policies."""
    noise = draw(stream, valid.shape)
    grades = raw_grades(valid, INITIAL_COUNT, noise["draws"])
    flags = np.stack([*(noise["copy"] < k for k in (4, 5, 50)), noise["coin"] < 31], axis=-1)
    bits = np.packbits(np.concatenate((grades == 1, flags), axis=-1), axis=-1, bitorder="little")
    outcomes = []
    for rule, threshold in CASES:
        scores = admit(rule, replicate(grades, noise["copy"], threshold), noise["coin"])
        winner = scores.argmax(-1)
        outcomes.append((winner + (scores.max(-1) << 6)).astype(np.uint8))
    return bits, np.stack(outcomes, axis=-1)


def decision(outcomes):
    tolerance = sqrt(log(2*len(CASES)/.01)/(2*len(outcomes)))
    checks = []
    for col, (rule, threshold) in enumerate(CASES):
        v = (make_channel(5, 4, Fraction(threshold, 1000)) if rule == "shared5"
             else make_channel(25, 14, SHARED, TIE))
        expected = float(1-(1-v.f)**64)
        hits = int((outcomes[:, col] >> 6).sum())
        actual = hits/len(outcomes)
        side = actual < .1 if expected < .1 else actual > .1
        checks.append({"arm": rule, "rho": threshold/1000, "hits": hits, "observed": actual,
                       "expected": expected, "pass": side and abs(actual-expected) <= tolerance})
    return {"trials": len(outcomes), "tolerance": tolerance, "checks": checks,
            "pass": all(row["pass"] for row in checks)}


def run(folder, *, trials=TRIALS):
    out = folder / "pressure"
    out.mkdir()
    ids, groups = all_wrong(folder)
    if len(ids) == 0:
        write(out/"report.json", {"pass": False, "trials": 0, "slates": 0})
        return
    if groups.any():
        raise ValueError("non-error entered pressure test")
    stream = rng("c3-copy-test")
    bits = np.lib.format.open_memmap(out/"flags.npy", mode="w+", dtype=np.uint8, shape=(trials, 64, 4))
    outcomes = np.empty((trials, len(CASES)), np.uint8)
    for start in range(0, trials, BLOCK):
        stop = min(start+BLOCK, trials)
        valid = groups[np.arange(start, stop) % len(ids)]
        bits[start:stop], outcomes[start:stop] = block(valid, stream)
    bits.flush()
    del bits
    save(out/"decisions.npz", ids=ids, outcomes=outcomes)
    write(out/"report.json", {**decision(outcomes), "slates": len(ids)})
