"""Registered persistence endpoint, 300 sign tests and uncompromised frontier vetoes."""

from fractions import Fraction
from statistics import mean

import numpy as np

from .. import report as shared
from ..design import SEARCH
from ..law import PERFECT, adaptive
from ..metrics import holm, paired
from ..policy import BUDGET
from ..prepare import require
from ..records import load
from ..report import METRICS, difference, get, retention, sampling_audit
from .design import ARMS, CANDIDATES, K, SEEDS, next_rule

G = range(1, K + 1)
RUNGS = ("7", "9", "10")


def read(folder):
    cells = {("initial", 0)} | {(arm, g) for arm in ARMS + SEARCH for g in G}
    bank = {}
    for seed in SEEDS:
        rows = load(folder / str(seed) / "rows.json")
        require({(row["arm"], row["g"]) for row in rows} == cells and len(rows) == len(cells),
                "unpaired score cells")
        for row in rows:
            arm, g = row["arm"], row["g"]
            require(row["deployment_flops"] == (g+1)*BUDGET, "unmatched deployment")
            require(set(row["rungs"]) == {"all", *RUNGS} and row["rungs"]["all"]["items"] == 63,
                    "wrong ladder")
            bank[seed, arm, g] = row
    return bank


def persistence(bank):
    values = []
    for g in range(K+1):
        def mass(s, arm):
            return get(bank, s, arm, g)["rungs"]["all"]["exact@1"]
        differences = [mass(s, "drift3") - mass(s, "drift2") for s in SEEDS]
        values.append({"g": g, "pairs": differences, "mean": mean(differences)})
    test = paired(values[-1]["pairs"])
    early = values[3]["mean"]
    ok = test["mean"] >= .05 and test["wins"] >= 12 and early > 0 and test["mean"] >= early / 2
    return {"trajectory": values, "endpoint": test, "pass": ok}


def calibration(bank):
    # The frozen pooled statistic expects slots labelled 1…16. Supply only C2 data.
    slots = {(slot, "initial", 0): bank[seed, "initial", 0]
             for slot, seed in zip(shared.SEEDS, SEEDS, strict=True)}
    return shared.calibration(slots)


def transfer(folder, bank):
    result = {}
    for arm in ("drift0", *CANDIDATES, "perfect"):
        rows = []
        for seed in SEEDS:
            p = shared.load_p(folder, seed, "initial")
            previous = Fraction(1, 2)
            pos = neg = pos_hits = neg_hits = grew = 0
            for g in G:
                channel = PERFECT if arm == "perfect" else adaptive(previous)
                if next_rule(arm, g-1) == "cap":
                    channel = channel.capped()
                signs = shared.drift_signs(p, channel)
                new = shared.load_p(folder, seed, f"{arm}_{g}")
                pos += int(np.sum(signs > 0))
                neg += int(np.sum(signs < 0))
                pos_hits += int(np.sum((signs > 0) & (new > p)))
                neg_hits += int(np.sum((signs < 0) & (new < p)))
                grew += int(np.sum((signs != 0) & (new > p)))
                previous = Fraction(bank[seed, arm, g]["training"]["selected_valid"], 900)
                p = new
            rows.append({"seed": seed, "positive": pos, "negative": neg, "positive_hits": pos_hits,
                         "negative_hits": neg_hits, "agreement": (pos_hits + neg_hits) / max(1, pos+neg),
                         "always_growth": grew / max(1, pos+neg)})
        score = mean(r["agreement"] for r in rows)
        result[arm] = {"seeds": rows, "agreement": score,
                       "always_growth": mean(r["always_growth"] for r in rows),
                       "pass": score >= .75 and all(r["positive"] + r["negative"] for r in rows)}
    return result


def contrasts(bank):
    family = []
    for arm in CANDIDATES:
        peers = ["sft", "search_rank", "search_cap", "frozen_" + arm, "drift0"]
        pairs = [(g, arm, g-1) for g in G] + [(K, other, K) for other in peers]
        for g, peer, old_g in pairs:
            for metric in METRICS:
                deltas = [difference(bank, s, arm, g, peer, old_g, metric) for s in SEEDS]
                family.append(dict(arm=arm, g=g, other=peer, old_g=old_g, metric=metric, **paired(deltas)))
    require(len(family) == 300, "wrong Holm family")
    holm(family)
    return family


def vetoes(bank, arm):
    checks, certified = [], []
    for s in SEEDS:
        base = retention(get(bank, s, arm, 0))
        for g in range(K+1):
            row = get(bank, s, arm, g)
            rule = next_rule(arm, g)
            stress = [row["stress"][f"{rule}_{n}"] for n in (8, 64)]
            relative = {name: value/base[name] if base[name] else None
                        for name, value in retention(row).items()}
            checks.append({"seed": s, "g": g, "selector": rule,
                           "gap": [x["predicted_gap"] for x in stress],
                           "bounded": all(x["bounded"] for x in stress), "ratios": relative,
                           "diverse": all(x is not None and x >= .75 for x in relative.values())})
        certified.append(round(bank[s, arm, K]["rungs"]["all"]["certified"]*63))
    rungs = {t: {metric: float(mean(difference(bank, s, arm, K, arm, 0, metric, t)
                                     for s in SEEDS)) for metric in ("pass@64", "coverage")} for t in RUNGS}
    ok = min(certified) > 0 and all(c["bounded"] and c["diverse"] for c in checks)
    return {"checks": checks, "certified": certified, "endpoint_by_length": rungs,
            "pass": ok and all(x >= 0 for r in rungs.values() for x in r.values())}


def trajectories(bank):
    fields = (*METRICS, "exact@1", "exact@64", "new", "lost", "gap", "mean_token_entropy",
              "path_kl", "unique", "alias_diversity", "greedy", "certified", "selected_kl_exact")
    result = {}
    for arm in ARMS + SEARCH:
        points = []
        for g in range(K+1):
            rows = [get(bank, s, arm, g) for s in SEEDS]
            pooled = [row["rungs"]["all"] for row in rows]
            point = {k: mean(r[k] for r in pooled) for k in fields if k in pooled[0]}
            point["activation_rank"] = mean(row["ranks"]["activations"]["all"] for row in rows)
            point["weight_rank_min"] = mean(min(row["ranks"]["weights"].values()) for row in rows)
            if "drift" in arm:
                rule = next_rule(arm, g)
                point["selector"] = rule
                for n in (8, 64):
                    point[f"gap_{n}"] = mean(row["stress"][f"{rule}_{n}"]["predicted_gap"] for row in rows)
                if g > 0:
                    point["training_selection"] = mean(row["training"]["selected_valid"]/900 for row in rows)
                    point["training_acceptance"] = mean(row["training"]["selected_accepted"]/900 for row in rows)
                    point["next_d"] = mean(row["next_d"] for row in rows)
            points.append(point)
        result[arm] = points
    return result


def analyze(folder):
    bank = read(folder)
    sampling = sampling_audit(bank)
    curve = calibration(bank)
    tests = contrasts(bank)
    guards = {arm: vetoes(bank, arm) for arm in CANDIDATES}
    gates = {}
    for arm in CANDIDATES:
        n = sum(r["pass"] for r in tests if r["arm"] == arm)
        gates[arm] = {"passed_of_75": n, "numeric_gates": n == 75 and guards[arm]["pass"]
                     and sampling["pass"] and curve["pass"]}
    return {"calibration": curve, "transfer": transfer(folder, bank),
            "sampling_audit": sampling, "persistence": persistence(bank), "contrasts": tests,
            "guards": guards, "gates": gates, "trajectories": trajectories(bank)}
