"""Test a count law separately from its effect on whole held-out programs."""

from math import isfinite
from statistics import mean

import numpy as np

from ..aliases.recount import recount
from ..exploration import comparison
from ..prepare import require
from ..records import load
from ..report import difference, sampling_audit
from . import check, design, finite, trial
from .audit import order_for
from .design import ARMS, CANDIDATE, FAMILY, K, PROJECTED, SEARCH, SEEDS


def projection(bank):
    stats, ok = {}, True
    for arm in PROJECTED:
        rows = [bank[s, arm, g]["projection"] for g in range(1, K+1) for s in SEEDS]
        keys = ("error", "target_error", "body_error")
        for r in rows:
            require(r["rows"] == 40 and len(r["all"]) == 40 and
                    all(0 < p < 1 for p in r["all"]), "projection mass")
            require(all(isfinite(r[k]) and r[k] >= 0 for k in keys), "projection errors")
            ok &= max(r[k] for k in keys) <= 1e-5
        stats[arm] = {"rows": sum(r["rows"] for r in rows), **{k: max(r[k] for r in rows) for k in keys}}
        for k in ("offset_rank", "surface_rank", "first_rank", "all"):
            stats[arm][k] = [float(np.mean([bank[s, arm, g]["projection"][k] for s in SEEDS]))
                             for g in range(1, K+1)]
    return {"arms": stats, "pass": ok}


def transfer(bank):
    forecast = load(trial.FORECAST)
    rows = {}
    for arm, order in finite.CASES:
        name = arm+"_"+order
        steps = finite.schedule(arm, order)
        counts, ends = [], []
        for s in SEEDS:
            groups = order_for(s)
            ids = np.flatnonzero(groups < 2 if order == "both" else groups == int(order == "large"))
            by_step = []
            for g, (b, c) in enumerate(steps, start=1):
                r = bank[s, arm, g]["projection"]
                require(all(r["batch"][i] == b and r["num"][i] == c.numerator and
                            r["den"][i] == c.denominator for i in ids), "wrong public schedule")
                x = [[r["admitted"][i], r["correct"][i]] for i in ids]
                require(all(type(u) is int and type(k) is int and 0 <= u <= k <= b for k, u in x),
                        "inadmissible count pair")
                by_step.append(x)
            counts.extend(np.array(by_step).transpose(1, 0, 2))
            ends.extend((r["numerator"][i], r["denominator"][i]) for i in ids)
        n = 320 if order == "both" else 160
        _, num, den = trial.follow(steps, n, counts=np.array(counts, dtype=np.uint8))
        require(np.array_equal(np.column_stack((num, den)), ends), "terminal integer probability")
        rows[name] = {**trial.stats(num, den, forecast["intervals"][name], extra=1e-5),
                      "at_threshold": int(np.sum(20*num == den)), "below": int(np.sum(20*num < den))}
    result = trial.summarize(rows, forecast)
    change = sum(rows[f"equal_{o}"]["below"]-rows[f"weight_{o}"]["below"] for o in finite.ORDERS)
    return {**result, "difference_in_rows": change, "pass": result["pass"] and change >= 16}


def discovery(bank):
    counts, gains = [], []
    for seed in SEEDS:
        end = bank[seed, CANDIDATE, K]["rungs"]["all"]
        counts.append(round(end["certified"]*63))
        gains.append(difference(bank, seed, CANDIDATE, K, CANDIDATE, 0, "coverage"))
    comparisons = {}
    for arm, peer in ((CANDIDATE, "equal"), ("spread", "invert")):
        changes = [bank[s, arm, K]["rungs"]["all"]["exact@64"]-
                   bank[s, peer, K]["rungs"]["all"]["exact@64"] for s in SEEDS]
        wins = sum(x > 0 for x in changes)
        comparisons[arm+"-"+peer] = {"differences": changes, "wins": wins, "mean": mean(changes),
                                     "pass": mean(changes) >= .01 and wins >= 12}
    return {"certified": counts, "coverage_gain": float(mean(gains)), "comparisons": comparisons,
            "pass": all(row["pass"] for row in comparisons.values())}


def analyze(folder):
    bank = comparison.read(design, folder)
    count = recount(folder, bank, design)
    check.check(folder, bank)
    tests = comparison.family(design, bank)
    diag = {"trial": load(trial.RECORD), "projection": projection(bank), "transfer": transfer(bank),
            "calibration": comparison.calibration(design, bank), "sampling": sampling_audit(bank),
            "discovery": discovery(bank)}
    diag["guards"] = comparison.vetoes(design, bank, diag["discovery"])
    passed = sum(x["pass"] for x in tests)
    return {**diag, "recounted": count, "contrasts": tests, "passed_of_95": passed,
            "numeric_gates": passed == FAMILY and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: comparison.trajectory(design, bank, arm) for arm in ARMS+SEARCH}}
