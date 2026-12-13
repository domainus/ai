"""Tier 1. Change the compiler that screens its own replacements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import comb
from time import perf_counter

import numpy as np

from .compiler import (G0, TOTAL, POPULAR, UNIFORM, School, Writer, apply, test, accepts)
from .docket import CLIENTS, WIDTH, QUOTA, RUNGS, workload
from .domain import HERE, seed
from .offspring import start, N
from .pilot import ATTEMPTS, digest, measure

STEPS, CLASSES, EXAMS = 6, 4, 24
KEEP = 2
ARMS = ("self", "static", "first", "flat", "sum", "random")
MODES = dict(strong=CLIENTS, sparse=2)


def shortlist(values, judge, key, arm):
    if arm == "random":
        return [int(x) for x in np.random.default_rng(key).permutation(N)[:KEEP]]
    return sorted(range(N), key=lambda i: -int(values[i] @ judge))[:KEEP]


def contest(schools, problems, candidates, judge, counts, arm, key):
    tic = perf_counter()
    values = np.zeros((N, len(G0)), dtype=np.int64)
    for i, rule in enumerate(candidates[1:]):
        for s in schools:
            _, v = s.learn(rule, "scout")
            values[i] += v
    shortlist_ids = shortlist(values, judge, key, arm)
    trials = [0]+[i+1 for i in shortlist_ids]
    earned = []
    for j in trials:
        paths = []
        for world, s in zip(problems, schools, strict=True):
            purchase, _ = s.learn(candidates[j], "field")
            hits = test(purchase, world["clients"], counts)
            paths.append(dict(proofs=purchase, success=hits))
        earned.append(paths)
    scores = [sum(v.bit_count() for path in p for v in path["success"]) for p in earned]
    best = max(range(len(trials)), key=lambda j: (scores[j], -trials[j]))
    return dict(candidates=candidates, judge=judge, scout=values.tolist(), trials=trials,
                field=earned, scores=scores, pick=trials[best], seconds=perf_counter()-tic)


def train(problems, traces):
    history = {}
    for mode, counts in MODES.items():
        history[mode] = {}
        for arm in ARMS:
            history[mode][arm] = []
    for g, (worlds, trace) in enumerate(zip(problems, traces, strict=True)):
        schools = [School(w["key"], w["support"]) for w in worlds]
        for mode, counts in MODES.items():
            for arm, log in history[mode].items():
                incumbent = log[-1]["live"] if log else G0
                teacher = log[0]["live"] if log else G0
                judge = {"self": incumbent, "first": teacher, "sum": TOTAL}.get(arm, G0)
                origin = G0 if arm == "flat" else incumbent
                offered = [incumbent]+[apply(origin, term) for term in trace["raw"]]
                row = contest(schools, worlds, offered, judge, counts, arm,
                              seed(worlds[0]["key"], g, "random"))
                row["live"] = offered[row["pick"]]
                log.append(row)
    return history


def policies(history):
    out = {"G0": G0, "future": TOTAL, "popular": POPULAR, "uniform": UNIFORM}
    for mode, family in history.items():
        for arm, rows in family.items():
            for i, row in enumerate(rows, 1):
                if arm == "self" or i == len(rows):
                    out[f"{mode}.{arm}.{i}"] = row["live"]
    return out


def prepare(systems, worlds):
    # Pure reset. Every action fixed before testing on the fresh clients.
    tic = perf_counter()
    schools = [School(w["key"], w["support"]) for w in worlds]
    data = {}
    for name, actor in systems.items():
        data[name] = [[s.learn(actor, k)[0] for k in range(ATTEMPTS)] for s in schools]
    return data, perf_counter()-tic


def report(data, worlds):
    metrics = {}
    for name, schedules in data.items():
        hits, capacities = [], []
        for w, plans in zip(worlds, schedules, strict=True):
            row = np.zeros((CLIENTS, len(RUNGS)), int)
            for purchases in plans:
                result = test(purchases, w["clients"], CLIENTS)
                accepts(w, purchases, result)
                row += [[z >> i & 1 for z in result] for i in range(CLIENTS)]
                capacities.append([m.bit_count() for m in purchases])
            hits.extend(row.tolist())
        metrics[name] = dict(hits=hits, total=int(np.sum(hits)), passes=measure(hits, RUNGS),
                             mean_writes=np.mean(capacities, axis=0).tolist(), gap=0)
    return metrics


def gate(mode, metrics, history):
    def read(name, k=1):
        return metrics[name]["passes"][str(k)]

    path = ["G0"]+[f"{mode}.self.{g}" for g in range(1, STEPS+1)]
    last = path[-1]
    others = ["G0", "future"]+[f"{mode}.{arm}.{STEPS}" for arm in ("static", "first", "flat", "sum")]
    live = history[mode]["self"]
    changes = [sorted(row["trials"][1:]) != sorted(1+i for i in
               shortlist(np.array(row["scout"]), G0, 0, "static")) for row in live[1:]]
    criteria = dict(steps=sum(read(y)["mean"] > read(x)["mean"]
                              for x, y in zip(path, path[1:])) >= 3,
                    margin=all(read(last, k)["mean"] >= .02+read(other, k)["mean"]
                               for k in (1, 4) for other in others),
                    frontier=all(read(last)["d"] > read(other)["d"] for other in others),
                    retained=read(last, 16)["mean"] >= read("G0", 16)["mean"],
                    acceptance=all(m["gap"] == 0 for m in metrics.values()),
                    changed=any(changes))
    return dict(passed=all(criteria.values()), tests=criteria, changes=changes,
                points=[metrics[x]["total"] for x in path])


def budget(counts):
    draws = STEPS*N
    paid = (KEEP+1)*STEPS*CLASSES
    enroll = draws*CLASSES+paid
    starts = ATTEMPTS*EXAMS
    def compile_cost(n):
        return dict(resets=n, proof_capacity=n*QUOTA*len(RUNGS),
                    max_actions=n*comb(WIDTH, QUOTA)*len(RUNGS))
    return dict(draws=draws, input=Writer.window*draws, output=len(Writer.grammar)*draws,
                forward=(Writer.window+len(Writer.grammar)-1)*draws, authoring=compile_cost(enroll),
                field_questions=paid*counts*len(RUNGS), transfer=compile_cost(starts),
                client_attempts=starts*CLIENTS*len(RUNGS))


def tasks(pool, key, shift, n):
    roots = [seed("academy", key, shift, j) for j in range(n)]
    return list(pool.map(workload, roots, [shift]*n))


def run(key, workers):
    clock = perf_counter()
    record = dict(key=key, provenance=start(["ACADEMY.md"]), budgets={k: budget(n)
                  for k, n in MODES.items()})
    writer = Writer()
    record["model"] = writer.setup
    traces = [writer.offer(key, g) for g in range(1, STEPS+1)]
    record["traces"] = traces
    print("edits", [t["raw"] for t in traces], flush=True)
    with ProcessPoolExecutor(workers) as pool:
        training = tasks(pool, key, False, CLASSES*STEPS)
        record["practice"] = [training[i:i+CLASSES] for i in range(0, len(training), CLASSES)]
        history = train(record["practice"], traces)
        record["history"] = history
        record["locked"] = digest(history)
        print("locked", record["locked"], "after", round(perf_counter()-clock, 1), flush=True)
        worlds = tasks(pool, key, True, EXAMS)
    schedules, elapsed = prepare(policies(history), worlds)
    record["compiled"] = digest(schedules)
    print("compiled", record["compiled"], flush=True)
    metrics = report(schedules, worlds)
    decision = {mode: gate(mode, metrics, history) for mode in MODES}
    record.update(transfer=worlds, compiler_seconds=elapsed, results=metrics, gate=decision,
                  elapsed=perf_counter()-clock)
    out = HERE/f"academy-{key}.json"
    with out.open("x") as f:
        json.dump(record, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(out, out.stat().st_size, decision, round(record["elapsed"], 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.seed, args.workers)
