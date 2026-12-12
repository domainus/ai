"""Test the allocation predictions separately from performance on entire unseen programs."""

from fractions import Fraction as Q
from math import isfinite
from statistics import mean

import numpy as np

from .audit import TABLE
from .forecast import ARMS as FORECAST_ARMS, HERE, tolerance, hit64
from ..records import load
from ..signed.report import exact_mean, sampling_audit
from ..parity.lottery import weights
from ..signed.recount import recount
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


def evidence(row, g, arm):
    """Verify the score budget after removing the one initial lead."""
    x = np.asarray(row["scores"])
    require(x.shape == (40, 8) and x.dtype.kind == "i" and
            np.all((-1104 <= x) & (x <= 1284)) and
            np.array_equal(row["batch"], design.BATCH) and
            (np.abs(x-design.prior(arm)).sum(-1) <=
             8*design.BATCH*g).all(), "score exposure")
    z = np.arange(24, 64)
    correct = TABLE[z//8, z % 8]
    diff = x[np.arange(40), correct, None]-x
    actual = 1/np.power(64/65, diff.astype(float)).sum(-1)
    diff[np.arange(40), correct] = 10000
    require(np.array_equal(diff.min(-1), row["margins"]) and
            np.max(np.abs(actual-row["all"])) < 1e-13, "score margins or law")
    return x


def ratio(row, answer):
    w = weights(row)
    return w[answer], sum(w)


def effect(samples, a, b, k, threshold):
    """Enclose pooled mean differences in 1-((d-n)/d)**k with integer arithmetic."""
    bits = 96
    scale = 1 << bits
    def lower(n, d):
        # Round the base of the miss probability up and its power up again.
        upper = scale-scale*n//d
        return scale-((upper**k+(1 << (bits*(k-1)))-1) >> (bits*(k-1)))

    def estimated(arm):
        pairs = samples[arm]
        return Q(sum(lower(n, d) for n, d in pairs), len(pairs)*scale)

    diff = estimated(a)-estimated(b)
    if abs(diff-threshold) <= Q(k+1, scale):
        def exact(arm):
            return mean(1-Q(d-n, d)**k for n, d in samples[arm])
        diff = exact(a)-exact(b)
    return diff


def public_margin(samples, cells):
    result = {}
    for a, b, stat, points, veto in (
        ("down", "up", "mass", 25, True), ("down", "up", "lead", 100, True),
        ("down", "up", "tail", 200, False), ("up", "down", "hit64", 70, False),
        ("up90", "down90", "mass", 45, True), ("up90", "down90", "lead", 85, True)):
        cutoff = Q(points, 1000)
        if stat in ("lead", "tail"):
            def frequency(arm):
                counts = [cells[f"{arm}_{size}"] for size in (176, 184)]
                return Q(sum(row[stat] for row in counts), sum(row["size"] for row in counts))
            diff = frequency(a)-frequency(b)
        else:
            diff = effect(samples, a, b, 1 if stat == "mass" else 64, cutoff)
        result[f"{a}-{b}@{stat}"] = {"gain": float(diff), "minimum": float(cutoff),
                                     "veto": veto, "pass": diff >= cutoff}
    return result


def initial_gap(bank, arm):
    y = np.arange(24, 64)
    truth = (y-24, TABLE[y//8, y % 8])
    odds = (65/64.)**design.prior(arm)
    law = odds/odds.sum(-1, keepdims=True)
    warm = np.array([bank[s, "initial", 0]["public_probe"]["deployed"] for s in SEEDS])
    p = warm[:, :, :8]+warm[:, :, 8:]
    require(p.shape == (len(SEEDS), 40, 8) and np.max(abs(p.sum(-1)-1)) < 1e-12, "warm public probe")
    return dict(warm=float(p[:, *truth].mean()), tilted=float(law[truth].mean()),
                tv=float(.5*np.abs(p-law).sum(-1).mean()))


def transfer(bank):
    record = load(HERE/"forecast.json")["cells"]
    cells, means, samples = {}, {}, {}
    ids = np.arange(24, 64)
    true, fav = TABLE[ids//8, ids % 8], (ids//8+ids % 8+1) % 8
    for arm in PROJECTED:
        means[arm] = []
        for g in range(1, K+1):
            data = [bank[s, arm, g]["projection"] for s in SEEDS]
            scores = np.stack([evidence(row, g, arm) for row in data])
            p = np.array([row["all"] for row in data])
            means[arm].append(float(p[:, true != fav].mean()))
        if arm not in FORECAST_ARMS:
            continue
        samples[arm] = [ratio(row[i], true[i]) for row in scores for i in np.flatnonzero(true != fav)]
        for parity, b in enumerate((176, 184)):
            key = f"{arm}_{b}"
            idx = np.flatnonzero((true != fav) & (ids % 2 == parity))
            n = len(idx)*len(SEEDS)
            require(n == record[key]["size"], "forecast stratum")
            if not n:
                cells[key] = {"size": 0, "pass": False}
                continue
            lead = int((scores[:, idx, true[idx]] > scores[:, idx, fav[idx]]).sum())
            ratios = [ratio(row[i], true[i]) for row in scores for i in idx]
            tail = sum(100*good < total for good, total in ratios)
            correct = np.array([a/b for a, b in ratios])
            require(np.array_equal(correct, p[:, idx].ravel()), "terminal public weights")
            stats = dict(mass=float(correct.mean()), lead=lead/n, tail=tail/n, hit64=float(hit64(correct).mean()))
            checks = {}
            for metric, observed in stats.items():
                pred = record[key][metric]
                checks[metric] = {"observed": observed, "predicted": pred,
                                  "pass": abs(pred-observed) <= tolerance(n)}
            cells[key] = {"size": n, "lead": lead, "tail": tail, "checks": checks, "tolerance": tolerance(n),
                          "pass": all(x["pass"] for x in checks.values())}
    complete = bool(cells) and all(x["size"] for x in cells.values())
    gains = public_margin(samples, cells) if complete else {}
    ok = complete and all(x["pass"] for x in cells.values()) and all(x["pass"] for x in gains.values() if x["veto"])
    return {"cells": cells, "means": means, "gains": gains,
            "joint_direction": complete and all(x["pass"] for x in gains.values()),
            "initial": {a: initial_gap(bank, a) for a in ("down", "down90")}, "pass": ok}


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
    for a, b, k, cutoff in (("down", "up", 1, 3), ("up90", "down90", 1, 30), ("up", "down", 64, 30)):
        changes = []
        for seed in SEEDS:
            pair = []
            for name in (a, b):
                with np.load(folder/str(seed)/f"{name}_{K}.npz", allow_pickle=False) as f:
                    pair.append(exact_mean(f["p"], k))
            changes.append(pair[0]-pair[1])
        wins = sum(x > 0 for x in changes)
        comparisons[f"{a}-{b}@{k}"] = {"metric": f"exact@{k}", "differences": list(map(float, changes)),
                                        "wins": wins, "mean": float(mean(changes)), "veto": k == 1,
                                        "minimum": cutoff/1000,
                                        "pass": mean(changes) >= Q(cutoff, 1000) and wins >= 10}
    return {"certified": counts, "coverage_gain": float(mean(gains)), "comparisons": comparisons,
            "pass": all(row["pass"] for row in comparisons.values() if row["veto"])}


def diagnostics():
    """Nominal additional dense forwards per examiner replica, kept out of paid search."""
    n, k, a = len(SEEDS), K, len(ARMS)
    work = {"warm_preference": n*63*cost(1), "reference_kl": n*k*a*63*128*F, "valid_and_greedy": n*(k*a+1)*2*63*F,
            "public_probe": n*(k*a+1)*2*40*cost(1),
            "projection_probe": n*len(PROJECTED)*(3*k-1)*40*cost(1)}
    return {**work, "total": sum(work.values())}


def analyze(folder):
    bank = comparison.read(design, folder)
    count = recount(folder, bank, design)
    replayed = check.check(folder, bank)
    tests = comparison.family(design, bank)
    diag = {"pressure": stress.measure(folder), "projection": projection(bank), "transfer": transfer(bank),
            "calibration": comparison.calibration(design, bank), "sampling": sampling_audit(bank),
            "discovery": discovery(bank, folder)}
    diag["guards"] = comparison.vetoes(design, bank, diag["discovery"])
    passed = sum(x["pass"] for x in tests)
    return {**diag, "diagnostic_dense": diagnostics(), "recounted": count, "replayed": replayed, "contrasts": tests, "passed_of_125": passed,
            "numeric_gates": passed == FAMILY and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: trajectory(arm, bank) for arm in ARMS+SEARCH}}
