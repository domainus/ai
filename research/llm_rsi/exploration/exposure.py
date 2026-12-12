"""Derive the registration's conditional count predictions from immutable public traces."""

from math import log, sqrt

import numpy as np

from ..dependence.panels import ROBUST
from ..prepare import require
from .design import CANDIDATE, K, SEEDS, exploration
from .task import TABLE


def expected_hits(q, width, v=ROBUST):
    """Candidates can have distinct lattice probabilities. Earlier rejection is required."""
    a, f = float(v.a), float(v.f)
    z = q*a + (1-q)*f
    rejected = np.cumprod(1-z[:, :width-1], axis=1)
    reach = np.column_stack((np.ones(len(q)), rejected))
    return (q[:, :width]*a*reach).sum(axis=1)


def count_targets(raw, arm, g):
    marked = raw["designated"]
    starts = raw["starts"][marked]
    first = raw["ops"][marked, 0]
    require(len(starts) == 480 and (first == g+2).all() and
            np.bincount(starts, minlength=8).tolist() == [60]*8, "designated exposure")
    actions = raw["tokens"][marked, :, 0]
    state = TABLE[first, starts]
    good = actions % 8 == state[:, None]
    require(np.array_equal(good, raw["valid"][marked]), "transition checker disagrees")
    scores = raw["scores"][marked]
    require(np.array_equal(raw["learn"][marked, 0], scores.any(-1)) and
            np.array_equal(raw["selected"][marked], scores.argmax(-1)), "incorrect mask or winner")
    # The original policy CDF is evaluated on a 53-bit uniform grid.
    mass = raw["first_mass"][marked]
    valid_alias = np.arange(16) % 8 == state[:, None]
    p = (mass*valid_alias[:, None, :]).sum(-1)
    eta = exploration(arm)
    q = (1-eta)*p+eta/8
    report = {}
    for width in (7, 8):
        sub = scores[:, :width]
        got = good[np.arange(len(first)), sub.argmax(-1)] & sub.any(-1)
        counts = np.bincount(starts[got], minlength=8)
        report[str(width)] = {"counts": counts.tolist(), "trials": len(first),
                              "predicted": float(expected_hits(q, width).sum())}
    return report


def calibration(name, n, observed, expected):
    tolerance = sqrt(log(2*162/.01)/(2*n))
    return {"name": name, "trials": n, "observed": observed, "predicted": expected,
            "tolerance": tolerance, "pass": abs(observed-expected) <= tolerance*n}


def analyze(bank):
    tests, diagnostics = [], {}
    for arm in (CANDIDATE, "local0"):
        cells = {}
        for n in ("7", "8"):
            counts, expected, total = [], 0., 0
            for seed in SEEDS:
                for g in range(1, K+1):
                    row = bank[seed, arm, g]["targets"][n]
                    require(row["trials"] == 480 and len(row["counts"]) == 8 and
                            all(0 <= c <= 60 for c in row["counts"]), "exposure record")
                    counts.extend(row["counts"])
                    expected += row["predicted"]
                    total += row["trials"]
                    if arm == CANDIDATE:
                        tests.append(calibration(f"{seed}/{g}/{n}", 480, sum(row["counts"]), row["predicted"]))
            if arm == CANDIDATE:
                tests.append(calibration(f"all/{n}", total, sum(counts), expected))
            cells[n] = {"min": min(counts), "below_eight": sum(c < 8 for c in counts), "cells": len(counts),
                        "zero": counts.count(0), "correct": sum(counts), "predicted": expected, "slates": total}
        diagnostics[arm] = cells
    require(len(tests) == 162, "wrong calibration family")
    ok = diagnostics[CANDIDATE]["8"]["min"] >= 8 > diagnostics["local0"]["8"]["min"]
    return {"rates": diagnostics, "tests": tests, "pass": ok and all(t["pass"] for t in tests)}
