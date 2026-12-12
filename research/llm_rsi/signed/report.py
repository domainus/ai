"""Test a signed score law separately from its effect on whole held-out programs."""

from fractions import Fraction as Q
from math import isfinite, log
from statistics import mean

import numpy as np

from .audit import TABLE
from .bound import BARRIERS
from .lottery import weights
from .recount import recount
from ..exploration import comparison
from ..prepare import require
from ..report import difference
from ..policy import cost, F
from . import check, design, stress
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


def evidence(row, g):
    """Rebuild each of the seven integer inequalities from the signed checkpoint."""
    x = np.asarray(row["scores"])
    require(x.shape == (40, 8) and x.dtype.kind == "i" and
            np.all((-1104 <= x) & (x <= 1104)) and
            np.array_equal(row["batch"], design.BATCH) and
            (np.abs(x).sum(-1) <= 8*design.BATCH*g).all(), "score exposure")
    z = np.arange(24, 64)
    correct = TABLE[z//8, z % 8]
    diff = x[np.arange(40), correct, None]-x
    actual = 1/np.power(64/65, diff.astype(float)).sum(-1)
    diff[np.arange(40), correct] = 10000
    require(np.array_equal(diff.min(-1), row["margins"]) and
            np.max(np.abs(actual-row["all"])) < 1e-13, "score margins or law")
    return diff.min(-1)


def exact_mean(p, k):
    """Mean discovery probability of the saved binary64 masses, with exact ties."""
    weights = [float(x).as_integer_ratio() for x in p]
    base = max(d for _, d in weights)
    total = sum((base-n*(base//d))**k for n, d in weights)
    return 1-Q(total, len(weights)*base**k)


def public_margin(bank):
    """Sum rational masses with directed rounding. Revert to fractions on boundary ambiguity."""
    scale = 1 << 96
    z = np.arange(24, 64)
    correct = TABLE[z//8, z % 8]
    rows = {}
    for arm in (CANDIDATE, "uniform"):
        rows[arm] = []
        for seed in SEEDS:
            for answer, x in zip(correct, bank[seed, arm, K]["projection"]["scores"], strict=True):
                w = weights(x)
                rows[arm].append((w[answer], sum(w)))
    n = len(rows[CANDIDATE])
    low = {arm: Q(sum(scale*a//b for a, b in v), scale*n) for arm, v in rows.items()}
    gap, unit = low[CANDIDATE]-low["uniform"], Q(1, scale)
    if abs(low[CANDIDATE]-Q(19, 20)) <= unit or abs(gap-Q(3, 20)) <= unit:
        low = {arm: sum(Q(a, b) for a, b in v)/n for arm, v in rows.items()}
        gap = low[CANDIDATE]-low["uniform"]
    return low[CANDIDATE] > Q(19, 20) and gap >= Q(3, 20)


def transfer(bank):
    rows, means, misses = {}, {}, []
    for arm in PROJECTED:
        means[arm] = []
        for g in range(1, K+1):
            data = [bank[s, arm, g]["projection"] for s in SEEDS]
            margins = np.stack([evidence(row, g) for row in data])
            mass = np.array([row["all"] for row in data])
            means[arm].append(float(mass.mean()))
            if arm != CANDIDATE:
                continue
            for parity, batch in enumerate((176, 184)):
                threshold = BARRIERS[batch][g-1]
                values = margins[:, parity::2]
                below = np.argwhere(values < threshold)
                misses.extend([dict(seed=SEEDS[i], row=24+2*int(j)+parity, g=g, gap=int(values[i, j]),
                                    threshold=threshold) for i, j in below])
                rows[f"{batch}_{g}"] = {"threshold": threshold, "size": values.size,
                                        "min_gap": int(values.min()), "misses": len(below),
                                        "min_mass": float(mass[:, parity::2].min())}
    gain = means[CANDIDATE][-1]-means["uniform"][-1]
    return {"cells": rows, "means": means, "misses": misses, "gain": gain,
            "pass": not misses and public_margin(bank)}


def trajectory(arm, bank):
    points = comparison.trajectory(design, bank, arm)
    if arm in ARMS and arm not in design.SFT:
        for g, point in enumerate(points[1:], 1):
            rows = [bank[s, arm, g]["training"] for s in SEEDS]
            point["training_context_truth"] = point.pop("training_selection")
            hits = sum(row["selected"]["tp"] for row in rows)
            kept = sum(row["learned"] for row in rows)
            point["training_true_pass"] = hits/(len(rows)*900)
            point["training_precision"] = hits/kept if kept else None
    return points


def discovery(bank, folder):
    counts, gains = [], []
    for seed in SEEDS:
        end = bank[seed, CANDIDATE, K]["rungs"]["all"]
        counts.append(round(end["certified"]*63))
        gains.append(difference(bank, seed, CANDIDATE, K, CANDIDATE, 0, "coverage"))
    comparisons = {}
    arm = CANDIDATE
    for peer, k, floor in (("uniform", 1, Q(1, 10)), ("positive", 1, Q(1, 20)), ("frozen", 64, Q(1, 20))):
        changes = []
        for seed in SEEDS:
            pair = []
            for name in (arm, peer):
                with np.load(folder/str(seed)/f"{name}_{K}.npz", allow_pickle=False) as f:
                    pair.append(exact_mean(f["p"], k))
            changes.append(pair[0]-pair[1])
        wins = sum(x > 0 for x in changes)
        comparisons[arm+"-"+peer] = {"metric": f"exact@{k}", "differences": list(map(float, changes)),
                                     "wins": wins, "mean": float(mean(changes)),
                                     "pass": mean(changes) >= floor and wins >= 12}
    return {"certified": counts, "coverage_gain": float(mean(gains)), "comparisons": comparisons,
            "pass": all(row["pass"] for row in comparisons.values())}


def diagnostics():
    """Nominal additional dense forwards per examiner replica, kept out of paid search."""
    n, k, a = len(SEEDS), K, len(ARMS)
    work = {"warm_preference": n*63*cost(1), "reference_kl": n*k*a*63*128*F, "valid_and_greedy": n*(k*a+1)*2*63*F,
            "public_probe": n*(k*a+1)*2*40*cost(1),
            "projection_probe": n*len(PROJECTED)*(3*k-1)*40*cost(1)}
    return {**work, "total": sum(work.values())}


def sampling_audit(bank):
    """At a rounded endpoint, retain and veto a contradictory outcome instead of aborting."""
    threshold = log(2*len(bank)*4/.01)
    highest, failed, boundary = 0., [], []
    for (seed, arm, g), row in bank.items():
        for rung, item in row["rungs"].items():
            n = item["items"]*128
            successes = item["tp"]+item["fn"]
            pred = item["exact@1"]
            require(0 <= pred <= 1, "invalid path mass")
            if pred in (0., 1.):
                if successes != n*pred:
                    failed.append([seed, arm, g, rung, None])
                    boundary.append([seed, arm, g, rung, successes, n, pred])
                continue
            score = stress.log_penalty(successes, n, pred)
            highest = max(highest, score)
            if score > threshold:
                failed.append([seed, arm, g, rung, score])
    return {"checks": len(bank)*4, "threshold": threshold, "max": highest, "boundary": boundary,
            "failed": failed, "pass": not failed}


def analyze(folder):
    bank = comparison.read(design, folder)
    count = recount(folder, bank, design)
    check.check(folder, bank)
    tests = comparison.family(design, bank)
    diag = {"pressure": stress.measure(folder), "projection": projection(bank), "transfer": transfer(bank),
            "calibration": comparison.calibration(design, bank), "sampling": sampling_audit(bank),
            "discovery": discovery(bank, folder)}
    diag["guards"] = comparison.vetoes(design, bank, diag["discovery"])
    passed = sum(x["pass"] for x in tests)
    return {**diag, "diagnostic_dense": diagnostics(), "recounted": count, "contrasts": tests, "passed_of_110": passed,
            "numeric_gates": passed == FAMILY and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: trajectory(arm, bank) for arm in ARMS+SEARCH}}
