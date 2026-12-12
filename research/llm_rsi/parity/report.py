"""Test the allocation predictions separately from performance on entire unseen programs."""

from fractions import Fraction as Q
from math import isfinite
from statistics import mean

import numpy as np

from .audit import TABLE
from .forecast import ARMS as FORECAST_ARMS, HERE, tolerance
from ..records import load
from ..signed.report import exact_mean, sampling_audit
from .lottery import weights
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
            np.all((-8832 <= x) & (x <= 8952)) and
            np.array_equal(row["batch"], design.BATCH) and
            (np.abs(x-design.prior(arm)).sum(-1) <=
             (64 if arm in ("drop", "slate", "shuffle") else 8)*design.BATCH*g).all(), "score exposure")
    z = np.arange(24, 64)
    correct = TABLE[z//8, z % 8]
    diff = x[np.arange(40), correct, None]-x
    actual = 1/np.power(64/65, diff.astype(float)).sum(-1)
    diff[np.arange(40), correct] = 10000
    require(np.array_equal(diff.min(-1), row["margins"]) and
            np.max(np.abs(actual-row["all"])) < 1e-13, "score margins or law")
    return x


def public_margin(samples, cells):
    """Enclose rational probability differences. Pay for full fractions only near a threshold."""
    scale = 1 << 96
    intervals = {}
    exact = {}
    for arm, rows in samples.items():
        nums = []
        for answer, x in rows:
            w = weights(x)
            nums.append((w[answer], sum(w)))
        exact[arm] = nums
        intervals[arm] = Q(sum(scale*n//d for n, d in nums), scale*len(nums))
    def frequency(arm):
        rows = [cells[f"{arm}_{b}"] for b in (176, 184)]
        return Q(sum(row["leading"] for row in rows), sum(row["size"] for row in rows))

    result = {}
    for a, b, mass, lead in (("quota", "signed", 45, 180), ("signed75", "quota75", 45, 120),
                             ("quota", "slate", 20, 45)):
        gap = intervals[a]-intervals[b]
        cutoff = Q(mass, 1000)
        if abs(gap-cutoff) <= Q(1, scale):
            gap = mean(Q(n, d) for n, d in exact[a])-mean(Q(n, d) for n, d in exact[b])
        diff = frequency(a)-frequency(b)
        result[a+"-"+b] = {"gain": float(gap), "lead_gap": float(diff),
                            "pass": gap >= cutoff and diff >= Q(lead, 1000)}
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
        if arm in ("quota", "signed", "quota75", "signed75", "slate"):
            samples[arm] = [(int(true[i]), row[i]) for row in scores for i in np.flatnonzero(true != fav)]
        for parity, b in enumerate((176, 184)):
            key = f"{arm}_{b}"
            idx = np.flatnonzero((true != fav) & (ids % 2 == parity))
            n = len(idx)*len(SEEDS)
            require(n == record[key]["size"], "forecast stratum")
            if not n:
                cells[key] = {"size": 0, "pass": False}
                continue
            lead = int((scores[:, idx, true[idx]] > scores[:, idx, fav[idx]]).sum())
            stats = dict(mass=float(p[:, idx].mean()), lead=lead/n)
            checks = {}
            for metric, observed in stats.items():
                pred = record[key][metric]
                checks[metric] = {"observed": observed, "predicted": pred,
                                  "pass": abs(pred-observed) <= tolerance(n)}
            cells[key] = {"size": n, "leading": lead, "checks": checks, "tolerance": tolerance(n),
                          "pass": all(x["pass"] for x in checks.values())}
    complete = bool(cells) and all(x["size"] for x in cells.values())
    gains = public_margin(samples, cells) if complete else {}
    ok = complete and all(x["pass"] for x in cells.values()) and all(x["pass"] for x in gains.values())
    return {"cells": cells, "means": means, "gains": gains,
            "initial": {a: initial_gap(bank, a) for a in ("quota", "quota75")}, "pass": ok}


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
    for a, b, k in (("quota", "signed", 1), ("signed75", "quota75", 1), ("signed", "quota", 64)):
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
                                        "pass": mean(changes) >= Q(1, 100) and wins >= 10}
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
    return {**diag, "diagnostic_dense": diagnostics(), "recounted": count, "replayed": replayed, "contrasts": tests, "passed_of_120": passed,
            "numeric_gates": passed == FAMILY and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: trajectory(arm, bank) for arm in ARMS+SEARCH}}
