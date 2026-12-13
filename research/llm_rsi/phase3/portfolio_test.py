"""Public capacity of an anonymous selector, before training any selector."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from math import comb
from time import perf_counter

import numpy as np

from . import harvest, portfolios as p, probe_school as school, teaching as t
from .domain import HERE, seed
from .offspring import start
from .pilot import ATTEMPTS, KS, digest, measure

BANKS, WORLDS, CAP = 6, 3, 12


def prepare(q, key, workers):
    traces = [q.propose(key, j+1) for j in range(p.BATCHES)]
    pool = p.offers(traces, key)
    return dict(key=key, traces=traces, **p.exercise(pool, key, workers))


def draw(bank):
    return p.offers(bank["traces"], bank["key"])


def options(bank):
    pool = draw(bank)
    choices = {name: p.choose(bank["observations"], rule) for name, rule in p.RULES.items()}
    menus = {name: (p.build(pool, x), CAP) for name, x in choices.items()}
    menus["6301"] = (harvest.fixed(), CAP)
    menus["pool"] = (menus["first"][0], CAP+1)
    return choices, menus


def run_course(graphs, root, systems, workers, repeats=ATTEMPTS):
    unique = list(dict.fromkeys(systems.values()))
    jobs = [(g, menu, seed(root, i), [(p.START, "true", cap)], repeats)
            for i, g in enumerate(graphs) for menu, cap in unique]
    records = list(workers.map(school.job, jobs))
    receipts = {}
    for i, sys in enumerate(unique):
        runs = [v[0][0] for v in records[i::len(unique)]]
        receipts[digest(sys)] = dict(costs=bytes(j for v in runs for j in v[0]).hex(),
                                     sha=digest([v[1] for v in runs]),
                                     counters=np.sum([v[2] for v in runs], axis=0).tolist())
    return dict(graphs=digest(graphs), receipts=receipts, checked=sum(r[1] for r in records),
                starts=len(records)*repeats, seconds=np.sum([r[2] for r in records], axis=0).tolist())


def recover(record, systems, size, repeats=ATTEMPTS):
    assert set(record["receipts"]) == {digest(v) for v in systems.values()}
    assert record["starts"] == len(record["receipts"])*size*repeats
    costs = {}
    for name, sys in systems.items():
        row = record["receipts"][digest(sys)]
        x = np.frombuffer(bytes.fromhex(row["costs"]), dtype=np.uint8).reshape(size, repeats)
        cap = sys[1]
        a, _, _, b, c = row["counters"]
        assert (x <= cap+1).all() and np.minimum(x, cap).sum() == a+b+c
        costs[name] = x
    return costs


def summary(tables):
    return {name: measure(np.vstack([a[name] for a in tables]).sum(axis=1), t.RUNGS)
            for name in tables[0]}


def ceiling(tables, choices):
    """At most one solver per bank. Optimize each k separately."""
    upper = {}
    for k in KS:
        denom = comb(ATTEMPTS, k)
        scores = np.array([[sum(denom-comb(ATTEMPTS-int(c), k) for c in tab[j].sum(axis=1))
                            for j in choices] for tab in tables])
        upper[str(k)] = dict(mean=float(scores.max(axis=1).sum()/(denom*sum(len(tab[choices[0]]) for tab in tables))),
                             winners=[choices[i] for i in scores.argmax(axis=1)])
    counts = np.array([[a[n].sum(axis=1).reshape(-1, len(t.RUNGS)).sum(axis=0)
                        for n in choices] for a in tables])
    best = counts.max(axis=1).sum(axis=0)
    threshold = sum(len(tab[choices[0]]) for tab in tables)*ATTEMPTS//len(t.RUNGS)
    upper["rung"] = best.tolist()
    upper["d"] = max((r for r, v in zip(t.RUNGS, best, strict=True) if 2*v >= threshold), default=0)
    return upper


def recount(record):
    plan = record["plan"]
    assert digest(plan) == record["lock"]
    assert len(plan["banks"]) == BANKS
    tabs = []
    for j, (bank, row) in enumerate(zip(plan["banks"], record["query"], strict=True)):
        assert bank["key"] == seed("bank", plan["key"], j)
        choices, menus = options(bank)
        assert digest(choices) == digest(bank["chosen"])
        costs = recover(row, menus, WORLDS*len(t.RUNGS))
        tabs.append({name: v <= menus[name][1] for name, v in costs.items()})
    return summary(tabs), ceiling(tabs, list(p.RULES))


def run(key):
    tic = perf_counter()
    source = start(["PORTFOLIO.md", "continuations-6301.json"])
    q = t.Tactics()
    banks, query = [], []
    with ProcessPoolExecutor(10) as workers:
        for j in range(BANKS):
            bank = prepare(q, seed("bank", key, j), workers)
            bank["chosen"] = options(bank)[0]
            banks.append(bank)
            print("bank", j, "distinct students", len(set(bank["chosen"].values())), flush=True)
        plan = dict(key=key, source=source, banks=banks)
        lock = digest(plan)
        print("fixed before public transfer", lock, flush=True)
        mid = perf_counter()
        for j, bank in enumerate(banks):
            root = seed("query", key, j)
            graphs = t.panel(root, WORLDS, True, workers)
            query.append(run_course(graphs, root, options(bank)[1], workers))
            print("public bank", j, query[-1]["starts"], flush=True)
    result = dict(plan=plan, lock=lock, query=query, runtime=q.setup,
                  seconds=dict(setup=mid-tic, transfer=perf_counter()-mid))
    with (HERE/f"portfolio-{key}.json").open("x") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.check:
        run(args.seed)
    results, bound = recount(json.loads((HERE/f"portfolio-{args.seed}.json").read_bytes()))
    for who, metrics in results.items():
        print(who, [round(v["mean"]*100, 2) for v in metrics.values()], metrics["1"]["d"])
    print(bound)
