"""Tier 1. Grade a trained planner by pairs of proofs it can actually supply."""

import argparse
import json
from math import ceil
from time import perf_counter

import numpy as np

from . import instruction as rules, proof_tape as tasks
from .domain import HERE, seed
from .offspring import start
from .pilot import digest, measure

ARMS = ("live", "static", "first", "flat", "plan")
CAPS = (7, 3)


def supplies(score, costs, budget):
    if score.shape != costs.shape or score.shape[-1] != 4 or not np.isfinite(score).all():
        raise ValueError("invalid prioritization")
    order = np.argsort(score, axis=-1, kind="stable")
    def take(values):
        ranked = np.take_along_axis(values, order, axis=-1)
        prefix = np.cumsum(ranked, axis=-1) <= budget
        return np.take_along_axis(prefix, np.argsort(order, axis=-1), axis=-1)
    completed = take(costs)
    estimate = take(np.maximum(score, 1))
    return tuple(p[:, :, tasks.PAIRS].all(axis=-1) for p in (completed, estimate))


def intervene(prev, j, word):
    return (*prev[:j], word, *prev[j+1:])


def fit(db, cap, offers, arm):
    current = first = rules.START
    history = []
    for j, menu in enumerate(offers):
        if arm == "static":
            ref = rules.START
        elif arm == "first":
            ref = first
        else:
            ref = current
        options = [ref, *((word,)*6 if arm == "flat" else intervene(ref, j, word) for word in menu)]
        scores = []
        for option in options:
            value, _ = rules.rank(db, option, cap, arm == "plan")
            won, _ = supplies(value, db.costs, tasks.FUND)
            scores.append(int(won.sum()))
        pick = scores.index(max(scores))
        if pick:
            current = options[pick] if arm == "flat" else intervene(current, j, menu[pick-1])
            if first == rules.START:
                first = current
        history.append(dict(ref=ref, scores=scores, pick=pick, recipe=current))
    return history


def assess(db, cap, recipe, control):
    budget = tasks.FUND
    if control == "pool":
        score = np.rint(db.target[..., 0]*db.scale[:, None, None, 0]
                        + db.center[:, None, None, 0])/6
        budget += ceil(12*cap/score.shape[1])
        pairs = np.full((len(score), 6, 2), -1)
    else:
        score, pairs = rules.rank(db, recipe, cap, control in ("plan", "prepaid"), control == "ridge")
    won, predicted = supplies(score, db.costs, budget)
    by_task = won.reshape(-1, 16, *won.shape[1:]).sum(axis=1)
    hits = by_task.reshape(-1, len(tasks.PLACEMENT), len(tasks.PAIRS)).transpose(0, 2, 1)
    return dict(recipe=recipe, purchases=digest(pairs.tolist()),
                mask=np.packbits(won).tobytes().hex(), hits=int(won.sum()),
                forecast=float(predicted.mean()), forecast_gap=float(predicted.mean()-won.mean()),
                passes=measure(hits, tasks.PLACEMENT), budget=budget), pairs


def evaluate(db, cap, records):
    results, pairs = {}, {}
    candidates = {"g0": rules.START, "pool": rules.START, "ridge": rules.START}
    candidates.update({arm: row[-1]["recipe"] for arm, row in records.items()})
    candidates.update({f"live{i}": row["recipe"] for i, row in enumerate(records["live"][:-1], 1)})
    candidates["prepaid"] = candidates["live"]
    for arm, recipe in candidates.items():
        results[arm], pairs[arm] = assess(db, cap, recipe, arm)
    decisions = gate_checks(results)
    arrays = {a: np.array([r["scores"] for r in records[a]]) for a in ("live", "static")}
    gains = [x[:, 1:]-x[:, :1] for x in arrays.values()]
    return dict(results=results, checks=decisions,
                changed_pairs=int((pairs["live"] != pairs["prepaid"]).any(axis=2).sum()),
                reversals=int((gains[0]*gains[1] < 0).sum()),
                edits=sum(i != j for i, j in zip(candidates["live"], rules.START)))


def gate_checks(out):
    def metric(a, k="1", field="mean"):
        return out[a]["passes"][k][field]
    series = [metric("g0"), *(metric("live"+str(j)) for j in range(1, 6)), metric("live")]
    tests = dict(slope=sum(x < y for x, y in zip(series, series[1:])) >= 3,
                 retain=metric("live", "16") >= metric("g0", "16"))
    for ref in ("first", "prepaid"):
        tests[ref] = metric("live") > metric(ref)
    for ref in ("static", "flat", "pool", "ridge"):
        tests[ref+"_rung"] = metric("live", field="d") > metric(ref, field="d")
        for k in ("1", "4"):
            tests[ref+"@"+k] = metric("live", k)-metric(ref, k) >= .02
    return tests


def run(key):
    clock = perf_counter()
    protocol = start(["INSTRUCTION.md"])
    dev, devlog = tasks.build(key, False)
    model = rules.Writer()
    proposals = [model.propose(seed(key, "teach"), i) for i in range(6)]
    offers = [[k[:-1] for k in draw["raw"]] for draw in proposals]
    print("menus", offers)
    histories = {str(c): {arm: fit(dev, c, offers, arm) for arm in ARMS} for c in CAPS}
    history = dict(seed=key, protocol=protocol, attempts=proposals, histories=histories,
                   practice_digest=devlog["digest"])
    frozen = digest(history)
    print("history", frozen)
    test, held = tasks.build(key, True)
    if frozen != digest(history):
        raise ArithmeticError("history changed")
    report = {str(c): evaluate(test, c, histories[str(c)]) for c in CAPS}
    for c in CAPS:
        info = report[str(c)]
        print(c, info["edits"], info["reversals"], info["changed_pairs"])
        print({k: (a["hits"], round(a["passes"]["4"]["mean"], 4), a["passes"]["1"]["d"])
               for k, a in info["results"].items()})
        print("missed", [k for k, result in info["checks"].items() if not result])
    work = dict(draws=36, padded=rules.Writer.window*36, output=6*36,
                per_arm={str(c): dict(reviews=42, development=42*6*4*(12*c+24*7),
                                     one_reset=12*c+28*7, portfolio_redeploy=42*6*4*(12*c+24*7)/(8*28))
                         for c in CAPS})
    results = dict(public=history, frozen=frozen, dev=devlog, transfer=held, decision=report,
                   passed=all(all(o["checks"].values()) for o in report.values()),
                   setup=model.setup, elapsed=perf_counter()-clock, work=work)
    with (HERE/f"instruction-{key}.json").open("x") as f:
        print(json.dumps(results, allow_nan=False, sort_keys=True, separators=(",", ":")), file=f)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--seed", type=int, required=True)
    run(args.parse_args().seed)
