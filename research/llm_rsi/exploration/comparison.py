"""Predeclared gate decisions on immutable evidence. Never load the secret or query a model."""

from math import log, sqrt
from statistics import mean

from ..design import DECISIONS
from ..metrics import holm, paired
from ..policy import BUDGET
from ..prepare import require
from ..records import load
from ..report import METRICS, difference, get
from ..admission.report import retention_all
from ..admission.evaluate import WIDTHS
from ..dependence.panels import M

RUNGS = ("6", "8", "10")


def read(design, folder):
    bank = {}
    expected = {("initial", 0)} | {(arm, g) for arm in design.ARMS+design.SEARCH for g in range(1, design.K+1)}
    for seed in design.SEEDS:
        rows = load(folder / str(seed) / "rows.json")
        require({(r["arm"], r["g"]) for r in rows} == expected and len(rows) == len(expected),
                "incomplete schedule")
        for row in rows:
            arm, g = row["arm"], row["g"]
            require(row["deployment_flops"] == (g+1)*BUDGET, "unmatched deployment")
            proposals = 63*DECISIONS*(g+1 if arm in design.SEARCH else 1)
            draws = 0 if g and design.deploy(arm) == "perfect" else proposals*M
            require(row["checks"] == proposals and row["grade_draws"] == draws, "wrong verifier cost")
            if not g:
                require(row["all_search_checks"] == proposals*(design.K+1) and row["all_search_grades"] == draws*(design.K+1),
                        "unaccounted search work")
            require(set(row["rungs"]) == {"all", *RUNGS} and row["rungs"]["all"]["items"] == 63
                    and all(row["rungs"][t]["items"] == 21 for t in RUNGS), "wrong ladder")
            bank[seed, arm, g] = row
    return bank


def calibration(design, bank):
    checks = []
    for rule in ("copy25", "fallback"):
        for n in WIDTHS:
            rows = [bank[s, "initial", 0]["stress"][rule][str(n)] for s in design.SEEDS]
            size = len(design.SEEDS)*63*(DECISIONS//n)
            require(sum(r["groups"] for r in rows) == size, "comparison group count")
            rate = sum(r["tp"]+r["fn"] for r in rows)/size
            pred = mean(r["predicted_accuracy"] for r in rows)
            tolerance = sqrt(log(2*8/.01)/(2*size))
            checks.append({"rule": rule, "width": n, "groups": size, "observed": rate,
                           "expected": pred, "tolerance": tolerance, "pass": abs(rate-pred) <= tolerance})
    return {"checks": checks, "pass": len(checks) == 8 and all(x["pass"] for x in checks)}


def trajectory(design, bank, arm):
    points = []
    for g in range(design.K+1):
        rows = [get(bank, s, arm, g) for s in design.SEEDS]
        pooled = [r["rungs"]["all"] for r in rows]
        fields = (*METRICS, "exact@1", "exact@64", "new", "lost", "certified", "mean_token_entropy",
                  "path_kl", "unique", "alias_diversity", "collision_fraction", "greedy", "selected_kl_exact")
        point = {k: mean(r[k] for r in pooled) for k in fields if k in pooled[0]}
        point["activation_rank"] = mean(r["ranks"]["activations"]["all"] for r in rows)
        point["weight_rank_min"] = mean(min(r["ranks"]["weights"].values()) for r in rows)
        rule = design.deploy(arm)
        scores = pooled if g else [r["proposal"][rule] for r in rows]
        point["gap"] = mean(r["gap"] for r in scores)
        if arm in design.ARMS:
            stress = [r["stress"] if g else r["stress"][rule] for r in rows]
            for n in ("8", "64"):
                point[f"gap_{n}"] = mean(x[n]["predicted_gap"] for x in stress)
                point[f"sample_gap_{n}"] = mean(x[n]["gap"] for x in stress)
                point[f"winner_{n}"] = mean(x[n]["accuracy"] for x in stress)
        if g and arm in design.ARMS and arm not in design.SFT:
            point["training_selection"] = mean(r["training"]["selected_valid"]/900 for r in rows)
            point["training_acceptance"] = mean(r["training"]["selected"]["acceptance"] for r in rows)
        if arm in design.ARMS and rule == "fallback":
            point["early_calls"] = mean(row["early_calls"] for row in rows)
            if g and arm not in design.SFT:
                point["training_retained"] = mean(row["training"]["learned"]/900 for row in rows)
        points.append(point)
    return points


def family(design, bank):
    tests = []
    pairs = [(g, design.CANDIDATE, g-1) for g in range(1, design.K+1)]
    pairs.extend((design.K, peer, design.K) for peer in design.CONTROLS)
    for g, other, old_g in pairs:
        for metric in METRICS:
            diffs = [difference(bank, s, design.CANDIDATE, g, other, old_g, metric) for s in design.SEEDS]
            tests.append(dict(g=g, other=other, old_g=old_g, metric=metric, **paired(diffs)))
    require(len(tests) == design.FAMILY, "changed model comparison family")
    holm(tests)
    return tests


def vetoes(design, bank, discoveries):
    checks = []
    for s in design.SEEDS:
        base = retention_all(bank[s, "initial", 0])
        for g in range(design.K+1):
            row = get(bank, s, design.CANDIDATE, g)
            stats = row["stress"] if g else row["stress"][design.deploy(design.CANDIDATE)]
            ratios = {k: x/base[k] if base[k] else None for k, x in retention_all(row).items()}
            checks.append({"seed": s, "g": g, "ratios": ratios,
                           "gaps": [stats[n]["predicted_gap"] for n in ("8", "64")],
                           "sample_gaps": [stats[n]["gap"] for n in ("8", "64")],
                           "diverse": all(x is not None and x >= .75 for x in ratios.values()),
                           "bounded": all(stats[n]["bounded"] for n in ("8", "64"))})
    changes = {t: {k: float(mean(difference(bank, s, design.CANDIDATE, design.K, design.CANDIDATE, 0, k, t)
                                 for s in design.SEEDS)) for k in ("pass@64", "coverage")} for t in RUNGS}
    ok = all(x["bounded"] and x["diverse"] for x in checks) and min(discoveries["certified"]) > 0
    return {"checks": checks, "endpoint_by_length": changes,
            "pass": ok and all(v >= 0 for row in changes.values() for v in row.values())}
