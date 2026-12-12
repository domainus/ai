"""Test a count law separately from its effect on whole held-out programs."""

from math import isfinite, log, sqrt
from pathlib import Path
from statistics import mean

import numpy as np

from ..aliases.recount import recount
from ..exploration import comparison
from ..prepare import require
from ..records import load
from ..report import difference, sampling_audit
from ..policy import cost, F
from . import check, design, stress
from .design import ARMS, CANDIDATE, FAMILY, FORECAST_ARMS, K, PROJECTED, SEARCH, SEEDS

FORECAST = Path(__file__).with_name("forecast.json")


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


def end_mass(bank, arm, seed):
    """Rebuild the deployed integer law, with Python integers and inclusive ties."""
    batch = [22, 23]*20
    num, den = [1]*40, [8]*40
    for g in range(1, K+1):
        row = bank[seed, arm, g]["projection"]
        require(row["batch"] == batch, "batch identity")
        for i, (b, k, u) in enumerate(zip(batch, row["admitted"], row["correct"], strict=True)):
            require(type(k) is int and type(u) is int and 0 <= u <= k <= b, "admission counts")
            num[i] = num[i]*b*g + u*den[i]
            den[i] *= b*g+k
        require(num == row["numerator"] and den == row["denominator"], "integer projection")
        require([x/y for x, y in zip(num, den, strict=True)] == row["all"], "mass reconstruction")
    return list(zip(num, den, strict=True))


def verify_boxes():
    forecast = load(FORECAST)
    require(forecast["precise"] is True and forecast["units"] == 2**30 and
            forecast["grid"] == 65536, "forecast precision")
    require(set(forecast["cells"]) == {f"{arm}_{b}" for arm in FORECAST_ARMS for b in (22, 23)},
            "forecast roster")
    widths = []
    for cell in forecast["cells"].values():
        require(set(cell) == {"mean", "retained"}, "forecast statistics")
        for lo, hi in cell.values():
            require(type(lo) is int and type(hi) is int and 0 <= lo <= hi <= 2**30
                    and 500*(hi-lo) <= 2**30, "forecast bounds")
            widths.append(hi-lo)
    require(forecast["max_width_units"] == max(widths), "forecast width")
    return forecast


def transfer(bank):
    forecast = verify_boxes()
    rows, means = {}, {}
    for arm in FORECAST_ARMS:
        ends = [end_mass(bank, arm, s) for s in SEEDS]
        means[arm] = mean(x/y for seq in ends for x, y in seq)
        for offset in (0, 1):
            key = f"{arm}_{22+offset}"
            pairs = [pair for seq in ends for pair in seq[offset::2]]
            require(len(pairs) == 320, "public cohort")
            values = dict(mean=mean(x/y for x, y in pairs), retained=mean(8*x >= y for x, y in pairs))
            checks = {}
            for name, value in values.items():
                low, high = [q/forecast["units"] for q in forecast["cells"][key][name]]
                radius = sqrt(log(40/.01)/(2*len(pairs)))+1e-5
                checks[name] = {"bound": [low, high], "observed": value, "radius": radius,
                                "pass": low-radius <= value <= high+radius}
            rows[key] = {"exact_ties": sum(8*x == y for x, y in pairs), "checks": checks,
                         "pass": all(c["pass"] for c in checks.values())}
    gaps = {key: means[CANDIDATE]-means[key] for key in ("shared", "fresh")}
    accepted = []
    for g in range(K+1):
        p = np.full(640, 1/8) if not g else np.concatenate(
            [bank[s, "shared", g]["projection"]["all"] for s in SEEDS])
        accepted.append(float(stress.predict(p, "shared", 8)[0].mean()))
    reversal = means["shared"] < .125 and accepted[-1] > accepted[0]
    ok = all(x["pass"] for x in rows.values()) and gaps["shared"] >= .04 and gaps["fresh"] >= .005
    return {"cells": rows, "means": means, "differences": gaps, "shared_acceptance": accepted,
            "goodhart": reversal, "pass": ok}


def discovery(bank):
    counts, gains = [], []
    for seed in SEEDS:
        end = bank[seed, CANDIDATE, K]["rungs"]["all"]
        counts.append(round(end["certified"]*63))
        gains.append(difference(bank, seed, CANDIDATE, K, CANDIDATE, 0, "coverage"))
    comparisons = {}
    arm = CANDIDATE
    for peer, floor in (("shared", .05), ("fresh", .005)):
        changes = [bank[s, arm, K]["rungs"]["all"]["exact@64"]-
                   bank[s, peer, K]["rungs"]["all"]["exact@64"] for s in SEEDS]
        wins = sum(x > 0 for x in changes)
        comparisons[arm+"-"+peer] = {"differences": changes, "wins": wins, "mean": mean(changes),
                                     "pass": mean(changes) >= floor and wins >= 12}
    return {"certified": counts, "coverage_gain": float(mean(gains)), "comparisons": comparisons,
            "pass": all(row["pass"] for row in comparisons.values())}


def diagnostics():
    """Nominal additional dense forwards per examiner replica, kept out of paid search."""
    n, k, a = len(SEEDS), K, len(ARMS)
    work = {"reference_kl": n*k*a*63*128*F, "valid_and_greedy": n*(k*a+1)*2*63*F,
            "public_probe": n*(k*a+1)*2*40*cost(1),
            "projection_probe": n*len(PROJECTED)*(3*k-1)*40*cost(1)}
    return {**work, "total": sum(work.values())}


def analyze(folder):
    bank = comparison.read(design, folder)
    count = recount(folder, bank, design)
    check.check(folder, bank)
    tests = comparison.family(design, bank)
    diag = {"pressure": stress.measure(folder), "projection": projection(bank), "transfer": transfer(bank),
            "calibration": comparison.calibration(design, bank), "sampling": sampling_audit(bank),
            "discovery": discovery(bank)}
    diag["guards"] = comparison.vetoes(design, bank, diag["discovery"])
    passed = sum(x["pass"] for x in tests)
    return {**diag, "diagnostic_dense": diagnostics(), "recounted": count, "contrasts": tests, "passed_of_100": passed,
            "numeric_gates": passed == FAMILY and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: comparison.trajectory(design, bank, arm) for arm in ARMS+SEARCH}}
