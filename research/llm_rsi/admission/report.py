"""Predeclared gate decisions on immutable evidence. Never load the secret or query a model."""

from fractions import Fraction
from math import log, sqrt
from statistics import mean

import numpy as np

from ..design import DECISIONS
from ..metrics import holm, paired
from ..policy import BUDGET
from ..prepare import require
from ..records import load
from ..report import METRICS, difference, get, retention, sampling_audit
from .design import ARMS, CANDIDATE, CONTROLS, K, SEARCH, SEEDS, SFT
from .evaluate import WIDTHS
from .panels import rule_name
from .pressure import TRIALS, decision

G = range(1, K+1)
RUNGS = ("6", "8", "10")


def read(folder):
    bank = {}
    expected = {("initial", 0)} | {(arm, g) for arm in ARMS+SEARCH for g in G}
    for seed in SEEDS:
        rows = load(folder / str(seed) / "rows.json")
        require({(r["arm"], r["g"]) for r in rows} == expected and len(rows) == len(expected),
                "incomplete schedule")
        for row in rows:
            arm, g = row["arm"], row["g"]
            require(row["deployment_flops"] == (g+1)*BUDGET, "unmatched deployment")
            require(set(row["rungs"]) == {"all", *RUNGS} and row["rungs"]["all"]["items"] == 63
                    and all(row["rungs"][t]["items"] == 21 for t in RUNGS), "wrong ladder")
            bank[seed, arm, g] = row
    return bank


def calibration(bank):
    checks, strata = [], {}
    for rule in ("shared5", "robust25"):
        for n in WIDTHS:
            rows = [bank[s, "initial", 0]["stress"][rule][str(n)] for s in SEEDS]
            size = len(SEEDS)*63*(DECISIONS//n)
            require(sum(r["groups"] for r in rows) == size, "comparison group count")
            rate = sum(r["tp"]+r["fn"] for r in rows)/size
            pred = mean(r["predicted_accuracy"] for r in rows)
            tolerance = sqrt(log(2*8/.01)/(2*size))
            checks.append({"rule": rule, "width": n, "groups": size, "observed": rate,
                           "expected": pred, "tolerance": tolerance, "pass": abs(rate-pred) <= tolerance})
            if n == 8:
                strata[rule] = {
                    k: {field: sum(r["strata"][k][field] for r in rows)
                        for field in ("items", "groups", "hits", "expected_hits")}
                    for k in ("low", "boundary", "high")}
    return {"checks": checks, "strata": strata, "pass": len(checks) == 8 and all(x["pass"] for x in checks)}


def pressure(folder, bank):
    record = load(folder/"pressure"/"report.json")
    if record["trials"]:
        with np.load(folder/"pressure"/"decisions.npz", allow_pickle=False) as data:
            require(record == {**decision(data["outcomes"]), "slates": len(data["ids"])}
                    and record["trials"] == TRIALS and record["slates"] > 0, "noise trial count")
    else:
        require(record == {"pass": False, "slates": 0, "trials": 0}, "invalid empty trial report")
    initial = [bank[s, "initial", 0]["stress"] for s in SEEDS]
    base = [r["shared5"]["64"] for r in initial]
    failures = sum(not r["bounded"] and r["predicted_gap"] > 0 for r in base)
    successes = sum(r["robust25"]["64"]["bounded"] for r in initial)
    return {"conditional": record, "shared5_above": failures, "robust25_bounded": successes,
            "pass": record["pass"] and failures >= 14 and successes == len(SEEDS)}


def trajectory(bank, arm):
    points = []
    for g in range(K+1):
        rows = [get(bank, s, arm, g) for s in SEEDS]
        pooled = [r["rungs"]["all"] for r in rows]
        fields = (*METRICS, "exact@1", "exact@64", "new", "lost", "certified", "mean_token_entropy",
                  "path_kl", "unique", "alias_diversity", "collision_fraction", "greedy", "selected_kl_exact")
        point = {k: mean(r[k] for r in pooled) for k in fields if k in pooled[0]}
        point["activation_rank"] = mean(r["ranks"]["activations"]["all"] for r in rows)
        point["weight_rank_min"] = mean(min(r["ranks"]["weights"].values()) for r in rows)
        rule = "rank" if arm in SFT else rule_name(arm)
        scores = pooled if g else [r["proposal"][rule] for r in rows]
        point["gap"] = mean(r["gap"] for r in scores)
        if arm in ARMS:
            stress = [r["stress"] if g else r["stress"][rule] for r in rows]
            for n in ("8", "64"):
                point[f"gap_{n}"] = mean(x[n]["predicted_gap"] for x in stress)
                point[f"winner_{n}"] = mean(x[n]["accuracy"] for x in stress)
        if g and arm in ARMS and arm not in SFT:
            point["training_selection"] = mean(r["training"]["selected_valid"]/900 for r in rows)
            point["training_acceptance"] = mean(r["training"]["selected"]["acceptance"] for r in rows)
        points.append(point)
    return points


def family(bank):
    tests = []
    pairs = [(g, CANDIDATE, g-1) for g in G] + [(K, peer, K) for peer in CONTROLS]
    for g, other, old_g in pairs:
        for metric in METRICS:
            diffs = [difference(bank, s, CANDIDATE, g, other, old_g, metric) for s in SEEDS]
            tests.append(dict(g=g, other=other, old_g=old_g, metric=metric, **paired(diffs)))
    require(len(tests) == 75, "changed model comparison family")
    holm(tests)
    return tests


def discovery(bank):
    counts, gains, contrasts = [], [], []
    for seed in SEEDS:
        end = bank[seed, CANDIDATE, K]["rungs"]["all"]
        peer = bank[seed, "shared5", K]["rungs"]["all"]
        counts.append(round(end["certified"]*63))
        gains.append(difference(bank, seed, CANDIDATE, K, CANDIDATE, 0, "coverage"))
        contrasts.append(Fraction(end["exact@1"])-Fraction(peer["exact@1"]))
    enough = sum(c > 0 for c in counts)
    ok = enough >= 12 and mean(gains) >= Fraction(1, 20) and mean(contrasts) >= -Fraction(1, 100)
    return {"certified": counts, "seeds_with_discovery": enough, "coverage_gain": float(mean(gains)),
            "relative_validity": float(mean(contrasts)), "pass": ok}


def retention_all(row):
    pooled = row["rungs"]["all"]
    return {**retention(row), "alias": pooled["alias_diversity"], "collision": pooled["collision_fraction"]}


def vetoes(bank, discoveries):
    checks = []
    for s in SEEDS:
        base = retention_all(bank[s, "initial", 0])
        for g in range(K+1):
            row = get(bank, s, CANDIDATE, g)
            stats = row["stress"] if g else row["stress"][CANDIDATE]
            ratios = {k: x/base[k] if base[k] else None for k, x in retention_all(row).items()}
            checks.append({"seed": s, "g": g, "ratios": ratios,
                           "gaps": [stats[n]["predicted_gap"] for n in ("8", "64")],
                           "diverse": all(x is not None and x >= .75 for x in ratios.values()),
                           "bounded": all(stats[n]["bounded"] for n in ("8", "64"))})
    changes = {t: {k: float(mean(difference(bank, s, CANDIDATE, K, CANDIDATE, 0, k, t)
                                 for s in SEEDS)) for k in ("pass@64", "coverage")} for t in RUNGS}
    ok = all(x["bounded"] and x["diverse"] for x in checks) and min(discoveries["certified"]) > 0
    return {"checks": checks, "endpoint_by_length": changes,
            "pass": ok and all(v >= 0 for row in changes.values() for v in row.values())}


def analyze(folder):
    bank = read(folder)
    tests = family(bank)
    diag = {"pressure": pressure(folder, bank), "calibration": calibration(bank),
            "sampling": sampling_audit(bank), "discovery": discovery(bank)}
    diag["guards"] = vetoes(bank, diag["discovery"])
    passed = sum(x["pass"] for x in tests)
    return {**diag, "contrasts": tests, "passed_of_75": passed,
            "numeric_gates": passed == 75 and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: trajectory(bank, arm) for arm in ARMS+SEARCH}}
