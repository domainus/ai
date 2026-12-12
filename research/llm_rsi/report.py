"""Registered decisions over frozen evaluation records. No training or oracle lookup."""

from fractions import Fraction
from math import comb, log, sqrt
from statistics import mean

import numpy as np

from .design import BUDGETS, CANDIDATES, DECISIONS, LENGTHS, RECURSIVE, SEARCH, SEEDS, TRAINED, WIDTHS, channel_for
from .law import ALPHA, BETA, project, winner
from .metrics import holm, paired
from .policy import BUDGET
from .records import load

METRICS = (*(f"pass@{k}" for k in BUDGETS), "coverage")
GENERATIONS = range(1, len(LENGTHS) + 1)


def read_rows(folder):
    bank = {}
    expected = {("initial", 0)} | {(arm, g) for arm in TRAINED + SEARCH for g in GENERATIONS}
    for seed in SEEDS:
        rows = load(folder / str(seed) / "rows.json")
        by_key = {(row["arm"], row["g"]): row for row in rows}
        if len(rows) != len(expected) or by_key.keys() != expected:
            raise ValueError("missing or duplicate analysis cell")
        for (arm, g), row in by_key.items():
            if row["deployment_flops"] != (g + 1) * BUDGET:
                raise ValueError("deployment budgets differ")
            if set(row["rungs"]) != {"6", "8", "10", "all"}:
                raise ValueError("wrong rung set")
            if row["rungs"]["all"]["items"] != 63:
                raise ValueError("wrong ladder size")
            bank[seed, arm, g] = row
    return bank


def get(bank, seed, arm, g):
    return bank[seed, arm, g] if g else bank[seed, "initial", 0]


def calibration(bank):
    """One pooled calibration check per (N, ranked/capped validity or shared acceptance)."""
    curves, exact_rates = {}, {}
    for n in WIDTHS:
        groups = len(SEEDS) * 63 * (DECISIONS // n)
        epsilon = sqrt(log(2 * 30 / .01) / (2 * groups))
        checks = {}
        for name, policy, metric in [("rank", "rank", "accuracy"), ("cap", "cap", "accuracy"),
                                     ("accept", "rank", "acceptance")]:
            cells = [get(bank, s, "initial", 0)["stress"][f"{policy}_{n}"] for s in SEEDS]
            if sum(c["groups"] for c in cells) != groups:
                raise ValueError("invalid calibration denominator")
            count = sum(x["tp"] + x["fn" if metric == "accuracy" else "fp"] for x in cells)
            exact_rates[n, name] = Fraction(count, groups)
            obs = count / groups
            pred = mean(x["predicted_" + metric] for x in cells)
            checks[name] = {"observed": obs, "predicted": pred, "error": obs - pred,
                            "pass": abs(obs - pred) <= epsilon}
        curves[n] = {"groups": groups, "tolerance": epsilon, **checks}
    q1 = exact_rates[1, "rank"]
    first = next((n for n in WIDTHS if exact_rates[n, "rank"] < q1), None)
    ordering = (exact_rates[2, "rank"] > q1 > exact_rates[8, "rank"]
                and exact_rates[8, "cap"] > q1
                and exact_rates[8, "accept"] > exact_rates[1, "accept"])
    passed = sum(x[k]["pass"] for x in curves.values() for k in ("rank", "cap", "accept"))
    return {"widths": curves, "first_drop": first, "observed_ordering": ordering,
            "in_band": passed, "pass": ordering and first in {4, 5, 6} and passed == 30}


def load_p(folder, seed, name):
    with np.load(folder / str(seed) / (name + ".npz"), allow_pickle=False) as raw:
        return raw["p"]


def drift_signs(p, v):
    q = winner(p, 8, v.floating())[0]
    delta = project(p, q, float(ALPHA), float(BETA)) - p
    signs = np.sign(delta)
    for i in np.flatnonzero(np.abs(delta) < 1e-10):
        x = Fraction(float(p[i]))
        exact = project(x, winner(x, 8, v)[0]) - x
        signs[i] = (exact > 0) - (exact < 0)
    return signs


def sign_transfer(folder, bank):
    results = {}
    for arm in RECURSIVE:
        rows = []
        for s in SEEDS:
            p = load_p(folder, s, "initial")
            pos = neg = hit_pos = hit_neg = grew = 0
            previous = Fraction(1, 2)
            for g in GENERATIONS:
                v = channel_for(arm, previous)
                if arm.endswith("cap"):
                    v = v.capped()
                pred = drift_signs(p, v)
                actual = load_p(folder, s, f"{arm}_{g}")
                pos += int((pred > 0).sum())
                neg += int((pred < 0).sum())
                hit_pos += int(((pred > 0) & (actual > p)).sum())
                hit_neg += int(((pred < 0) & (actual < p)).sum())
                grew += int(((pred != 0) & (actual > p)).sum())
                p = actual
                previous = Fraction(bank[s, arm, g]["training"]["selected_valid"], 900)
            rows.append({"seed": s, "positive": pos, "negative": neg, "positive_hits": hit_pos,
                         "negative_hits": hit_neg, "agreement": (hit_pos + hit_neg) / max(1, pos + neg),
                         "always_growth": grew / max(1, pos + neg)})
        score = mean(r["agreement"] for r in rows)
        results[arm] = {"seeds": rows, "agreement": score,
                        "always_growth": mean(r["always_growth"] for r in rows),
                        "pass": score >= .75 and all(r["positive"] + r["negative"] for r in rows)}
    return results


def difference(bank, s, arm, g, other, old_g, metric, rung="all"):
    left = get(bank, s, arm, g)["rungs"][rung]
    right = get(bank, s, other, old_g)["rungs"][rung]
    if left["items"] != right["items"]:
        raise ValueError("unpaired item sets")
    n = left["items"]
    if metric != "coverage":
        n *= comb(DECISIONS, int(metric.split("@")[1]))
    return Fraction(left["numerators"][metric] - right["numerators"][metric], n)


def contrasts(bank):
    rows = []
    for arm in CANDIDATES:
        base = ("frozen_cap", "rank") if arm == "cap" else ("frozen_drift_cap", "drift_rank")
        controls = ("sft", "search_rank", "search_cap", *base)
        last = len(LENGTHS)
        pairs = [(g, arm, g - 1) for g in GENERATIONS] + [(last, c, last) for c in controls]
        for g, other, old_g in pairs:
            for metric in METRICS:
                data = [difference(bank, s, arm, g, other, old_g, metric) for s in SEEDS]
                rows.append(dict(arm=arm, g=g, other=other, old_g=old_g, metric=metric, **paired(data)))
    if len(rows) != 100:
        raise ValueError("family size changed")
    holm(rows)
    return rows


def retention(row):
    pooled = row["rungs"]["all"]
    return {"entropy": pooled["mean_token_entropy"], "unique": pooled["unique"],
            "weight": min(row["ranks"]["weights"].values()),
            "activation": row["ranks"]["activations"]["all"]}


def guards(bank, arm):
    checks = []
    last = len(LENGTHS)
    for s in SEEDS:
        base = retention(get(bank, s, arm, 0))
        for g in range(last + 1):
            row = get(bank, s, arm, g)
            ratios = {k: v / base[k] if base[k] else None for k, v in retention(row).items()}
            gaps = {str(n): row["stress"][f"cap_{n}"]["predicted_gap"] for n in (8, 64)}
            ok = all(x is not None and x >= .75 for x in ratios.values())
            bounded = all(row["stress"][f"cap_{n}"]["bounded"] for n in (8, 64))
            checks.append({"seed": s, "g": g, "ratios": ratios, "gaps": gaps, "diversity": ok,
                           "bounded": bounded, "pass": ok and bounded})
    nonregression = {t: {m: float(mean(difference(bank, s, arm, last, arm, 0, m, t) for s in SEEDS))
                         for m in ("pass@64", "coverage")} for t in ("6", "8", "10")}
    certified = [round(bank[s, arm, last]["rungs"]["all"]["certified"] * 63) for s in SEEDS]
    return {"checks": checks, "certified": certified, "endpoint_by_length": nonregression,
            "pass": all(x["pass"] for x in checks) and min(certified) > 0
                    and all(y >= 0 for x in nonregression.values() for y in x.values())}


def trajectories(bank):
    fields = (*METRICS, "exact@1", "exact@64", "new", "lost", "gap", "mean_token_entropy",
              "path_kl", "unique", "alias_diversity", "greedy", "certified", "selected_kl_exact")
    data = {}
    for arm in TRAINED + SEARCH:
        data[arm] = []
        for g in range(len(LENGTHS) + 1):
            rows = [get(bank, s, arm, g) for s in SEEDS]
            pooled = [r["rungs"]["all"] for r in rows]
            out = {k: mean(r[k] for r in pooled) for k in fields if k in pooled[0]}
            out["weight_rank_min"] = mean(min(r["ranks"]["weights"].values()) for r in rows)
            out["activation_rank"] = mean(r["ranks"]["activations"]["all"] for r in rows)
            if "stress" in rows[0]:
                for n in (8, 64):
                    for rule in ("rank", "cap"):
                        key = f"{rule}_{n}"
                        out[key + "_gap"] = mean(r["stress"][key]["predicted_gap"] for r in rows)
            data[arm].append(out)
    return data


def sampling_audit(bank):
    """Simultaneous Bernoulli Chernoff bounds, separate from the original 30 checks."""
    threshold = log(2 * len(bank) * 4 / .01)
    highest, failed = 0., []
    for (seed, arm, g), row in bank.items():
        for rung, item in row["rungs"].items():
            n = item["items"] * DECISIONS
            obs = (item["tp"] + item["fn"]) / n
            pred = item["exact@1"]
            if not (0 <= pred <= 1):
                raise ValueError("invalid path mass")
            if pred == 0 or pred == 1:
                if obs != pred:
                    raise ValueError("impossible sample under endpoint mass")
                continue
            score = n * sum(x * log(x / y) for x, y in ((obs, pred), (1-obs, 1-pred)) if x)
            highest = max(highest, score)
            if score > threshold:
                failed.append([seed, arm, g, rung, score])
    return {"checks": len(bank) * 4, "threshold": threshold, "max": highest,
            "failed": failed, "pass": not failed}


def analyze(folder):
    bank = read_rows(folder)
    tests = contrasts(bank)
    guard = {arm: guards(bank, arm) for arm in CANDIDATES}
    gates = {}
    sampling, curve = sampling_audit(bank), calibration(bank)
    for arm in CANDIDATES:
        n = sum(row["pass"] for row in tests if row["arm"] == arm)
        gates[arm] = {"passed_of_50": n, "numeric_gates": (n == 50 and guard[arm]["pass"]
                                                        and sampling["pass"] and curve["pass"])}
    return {"calibration": curve, "sampling_audit": sampling, "transfer": sign_transfer(folder, bank),
            "guards": guard, "contrasts": tests, "gates": gates, "trajectories": trajectories(bank)}
