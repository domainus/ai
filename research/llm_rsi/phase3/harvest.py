"""Measure how many actual refutations come from the discarded probes."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import cases, implication as d, teaching as t
from .domain import HERE, seed
from .offspring import start
from .pilot import ATTEMPTS, digest, measure

PRIMARY, STOP = 12, 24


def fixed():
    data = json.loads((HERE/"continuations-6301.json").read_bytes())
    if digest(data["histories"]) != data["freeze"]:
        raise ValueError("prior trace changed")
    return t.roster(data["histories"]["traces"][-1])


def trial(args, methods=d.METHODS):
    graph, key, menu = args
    problem = cases.Problem(graph)
    d.kernel()
    rows = {}
    for mode in methods:
        before = perf_counter()
        results = [d.solve(problem, menu, t.EXPERT, STOP, seed(key, j), mode)
                   for j in range(ATTEMPTS)]
        mid = perf_counter()
        seen, costs, counters = set(), [], []
        for p, stats in results:
            if p is not None and p not in seen:
                d.verify(graph, p, STOP, mode)
                seen.add(p)
            if p is None and stats[0]+stats[3]+stats[4] != STOP:
                raise ValueError("early failure on critical graph")
            costs.append(len(p) if p is not None else STOP+1)
            counters.append(stats)
        end = perf_counter()
        rows[mode] = dict(costs=costs, counters=counters, checked=len(seen),
                          proofs=sha256(repr(results).encode()).hexdigest(),
                          solver=mid-before, replay=end-mid)
    return rows


def tally(rows):
    summary, won = {}, {}
    for name in d.METHODS:
        costs = np.asarray([r[name]["costs"] for r in rows])
        def at(k):
            return measure((costs <= k).sum(axis=1), t.RUNGS)
        won[name] = costs <= PRIMARY
        stats = np.asarray([r[name]["counters"] for r in rows]).sum(axis=(0, 1))
        assert stats[0]+stats[3]+stats[4] == np.minimum(costs, STOP).sum()
        summary[name] = dict(primary=at(PRIMARY), doubled=at(STOP), gap=0,
                             by_round=[int((costs <= k).sum()) for k in range(STOP+1)],
                             counters=stats.tolist(), **{x: sum(r[name][x] for r in rows)
                             for x in ("checked", "solver", "replay")})
    for a, b in (("force", "branch"), ("agree", "force"), ("agree", "branch")):
        summary[a]["vs_"+b] = dict(gained=int((won[a] & ~won[b]).sum()),
                                    lost=int((won[b] & ~won[a]).sum()))
    return summary


def run(key):
    tic = perf_counter()
    menu = fixed()
    source = start(["HARVEST.md", "continuations-6301.json"])
    lock = digest([source, menu, t.EXPERT, key])
    print("Fixed before public graphs", lock, flush=True)
    root = seed("implication", key)
    with ProcessPoolExecutor(10) as pool:
        graphs = t.panel(root, t.WORLDS, True, pool)
        rows = list(pool.map(trial, [(x, seed(root, i), menu) for i, x in enumerate(graphs)]))
    summary = tally(rows)
    for name, values in summary.items():
        print(name, values["by_round"], values["primary"]["1"]["d"], values["solver"], values["replay"])
    out = dict(seed=key, lock=lock, source=source, menu=menu, graphs=digest(graphs),
               data=rows, summary=summary, elapsed=perf_counter()-tic)
    with (HERE/f"harvest-{key}.json").open("x") as f:
        json.dump(out, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    run(p.parse_args().seed)
