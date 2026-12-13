"""One public transfer test of an editable outcome-to-search update."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np

from . import harvest, irreducible as ir, probe_school as s, teaching as t
from .domain import HERE, seed
from .offspring import start
from .pilot import ATTEMPTS, digest, measure


def system(program, mode="true", cap=s.ROUNDS):
    return program, mode, cap


def school(key, menu, traces, pool, arms=s.ARMS):
    graphs = [ir.assemble(seed("practice", key, i), [15]*d) for i, d in enumerate(s.PRACTICE)]
    current = s.pupils(arms)
    history = []
    for g, trace in enumerate(traces):
        panel = s.contest(current, s.words(trace), g)
        items = [system(recipe) for group in panel.values() for recipe in group]
        records, audit = s.play(pool, graphs, menu, seed("class", key), items, 1)
        costs = {program: v["costs"] for (program, _, _), v in records.items()}
        current, log = s.select(current, panel, costs)
        history.append(dict(choices=log, tables=panel, audit=audit,
                            receipts=[dict(recipe=p, **v) for (p, _, _), v in records.items()]))
        print("generation", g+1, {a: b["choice"] for a, b in log.items()}, flush=True)
    return dict(graphs=digest(graphs), rows=history)


def deploy(history):
    systems = dict(G0=system(s.BASE), Pool=system(s.BASE, cap=s.POOL),
                   Hand=system(s.BASE+("-5FH",)), Shape=system(s.BASE+("-5AH",)))
    for view in s.VIEWS:
        for i, row in enumerate(history, 1):
            program = row["choices"][view+".live"]["recipe"]
            systems[f"{view}.{i}"] = system(program)
        for arm in ("bank", "flat"):
            systems[f"{view}.{arm}"] = system(history[-1]["choices"][view+"."+arm]["recipe"])
        for mode in ("blind", "rotated"):
            systems[f"{view}.{mode}"] = system(program, mode)
    return systems


def monitor(key, menu, systems, pool):
    root = seed("probe-transfer", key)
    graphs = t.panel(root, t.WORLDS, True, pool)
    data, audit = s.play(pool, graphs, menu, root, systems.values(), ATTEMPTS)
    summary = {}
    for name, sys in systems.items():
        costs = data[sys]["costs"]
        hits = (np.asarray(costs).reshape(-1, ATTEMPTS) <= sys[2]).sum(axis=1)
        z = measure(hits, t.RUNGS)
        summary[name] = dict(passes=z, hits=int(hits.sum()), gap=0, data=digest(sys))
        print(name, int(hits.sum()), [round(v["mean"], 4) for v in z.values()], z["1"]["d"])
    receipts = {digest(k): dict(v, costs=bytes(v["costs"]).hex()) for k, v in data.items()}
    return dict(graphs=digest(graphs), audit=audit, results=summary, receipts=receipts)


def gate(results, history):
    def metric(name, k="1", field="mean"):
        return results[name]["passes"][k][field]

    def improves(a, b):
        return (all(metric(a, k)-metric(b, k) >= .02 for k in ("1", "4")) and
                metric(a, "1", "d") > metric(b, "1", "d"))

    checks = {}
    for view in s.VIEWS:
        names = ["G0"]+[f"{view}.{i}" for i in range(1, s.STEPS+1)]
        end = names[-1]
        decisions = [r["choices"] for r in history]
        checks[view] = dict(progress=sum(metric(a) < metric(b) for a, b in zip(names, names[1:])) >= 3,
                            retains=metric(end, "16") >= metric("G0", "16"),
                            changes=any(r[view+".bank"]["choice"] != r[view+".live"]["choice"]
                                        for r in decisions[1:]),
                            exact=all(q["gap"] == 0 for q in results.values()))
        for control in ("G0", "Pool", "Hand", "Shape", view+".bank", view+".flat"):
            checks[view][control] = improves(end, control)
        for control in ("blind", "rotated"):
            checks[view][control] = all(metric(end, k) > metric(view+"."+control, k)
                                        for k in ("1", "4"))
    return dict(passed=all(all(v.values()) for v in checks.values()), checks=checks)


def charges():
    trials = s.STEPS*(s.Writer.batch+1)*len(s.PRACTICE)
    students = t.WORLDS*len(t.RUNGS)*ATTEMPTS
    total = (students+trials)*s.ROUNDS
    draws = s.STEPS*s.Writer.batch
    return dict(draws=draws, prompt=s.Writer.window*draws, output=len(s.Writer.grammar)*draws,
                forward=draws*(s.Writer.window+len(s.Writer.grammar)-1),
                practice=trials, transfers=students, paid=total,
                pool=students*s.POOL, extra=students*s.POOL-total)


def run(key):
    tic = perf_counter()
    source = start(["PROBE.md", "continuations-6301.json"])
    menu = harvest.fixed()
    q = s.Writer()
    traces = [q.propose(key, g+1) for g in range(s.STEPS)]
    print("Offers fixed", digest(traces), flush=True)
    timing = {"model": perf_counter()-tic}
    with ProcessPoolExecutor(10) as pool:
        mid = perf_counter()
        practice = school(key, menu, traces, pool)
        systems = deploy(practice["rows"])
        lock = digest([source, menu, traces, practice, systems, key])
        print("Fixed before public transfer", lock, flush=True)
        timing["school"] = perf_counter()-mid
        mid = perf_counter()
        evaluation = monitor(key, menu, systems, pool)
        timing["monitor"] = perf_counter()-mid
    verdict = gate(evaluation["results"], practice["rows"])
    print(verdict)
    timing["elapsed"] = perf_counter()-tic
    record = dict(seed=key, sources=source, menu=menu, traces=traces, runtime=q.setup,
                  charges=charges(), practice=practice, lock=lock, systems=systems,
                  monitor=evaluation, gate=verdict, seconds=timing)
    with (HERE/f"probe-{key}.json").open("x") as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    run(p.parse_args().seed)
