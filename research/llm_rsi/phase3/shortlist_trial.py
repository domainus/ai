"""One public reset and crossover test of reranker training instructions."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from fractions import Fraction
from math import ceil, comb
from time import perf_counter

import numpy as np

from . import portfolio_test as pt, portfolios as p, shortlist as h, shortlist_school as s, teaching as t
from .domain import HERE, seed
from .offspring import start
from .pilot import ATTEMPTS, digest
from .probe_review import compare

BUILDS, WORLDS = 6, 5


def charges():
    draws = s.STEPS*s.Writer.batch
    tactics = (s.STEPS+BUILDS)*p.BATCHES*t.Tactics.batch
    input_ = s.Writer.window*draws+t.Tactics.window*tactics
    output = draws*len(s.Writer.grammar)+tactics*len(t.Tactics.grammar)
    probes = len(p.COURSE)*(p.COUNT//8)
    school = s.STEPS*(probes+len(s.PRACTICE)*(1+s.Writer.batch)*s.CAP)
    tests = BUILDS*WORLDS*len(t.RUNGS)*ATTEMPTS
    pool_cap = s.CAP+ceil(school/tests)
    return dict(tactics=tactics, instructions=draws, inputs=input_, outputs=output,
                forward=input_+output-draws-tactics, teaching=school, reset=probes*BUILDS,
                attempts=tests, total=school+tests*s.CAP+probes*BUILDS, pool_cap=pool_cap,
                pool=tests*pool_cap+probes*BUILDS)


def archive(training):
    return {name: [row for b in training for row in b[name]] for name in ("observations", "features")}


def graduates(history, training, bank):
    fixed = archive(training)
    systems = {"old": s.system(bank, (), distinct=False), "G0": s.system(bank, ()),
               "hand": s.system(bank, s.BASELINE),
               "pool": s.system(bank, (), cap=charges()["pool_cap"])}
    for view in s.VIEWS:
        label = view+".live"
        for j, row in enumerate(history, 1):
            recipe = row["review"][label]["rule"]
            systems[f"{view}.{j}"] = s.system(bank, recipe)
        systems[view+".archive"] = s.system(fixed, recipe)
        systems[view+".rotate"] = s.system(bank, recipe, rotate=p.COUNT//2)
        for mode in ("bank", "flat"):
            name = view+"."+mode
            systems[name] = s.system(bank, row["review"][name]["rule"])
    return systems


def pass_rate(tables, name, k):
    trials = np.vstack([b[name] for b in tables])
    if trials.dtype != np.bool_ or trials.shape[1] != ATTEMPTS or not 1 <= k <= ATTEMPTS:
        raise ValueError("start matrix")
    denom = comb(ATTEMPTS, k)
    total = sum(denom-comb(ATTEMPTS-int(n), k) for n in trials.sum(axis=1))
    return Fraction(total, denom*len(trials))


def verdict(history, tables):
    results = pt.summary(tables)
    def value(name, k=1):
        return pass_rate(tables, name, k)

    checks = {}
    for view in s.VIEWS:
        path = ["G0"]+[f"{view}.{j}" for j in range(1, s.STEPS+1)]
        end = path[-1]
        tests = dict(progress=sum(value(a) < value(b) for a, b in zip(path, path[1:])) >= 3,
                     retained=value(end, 16) >= value("G0", 16),
                     changed=any(row["review"][view+".bank"]["choice"] !=
                                 row["review"][view+".live"]["choice"] for row in history[1:]))
        for ctrl in ("old", "G0", "hand", "pool", view+".bank", view+".flat"):
            tests[ctrl] = (all(value(end, k)-value(ctrl, k) >= Fraction(1, 50) for k in (1, 4))
                           and results[end]["1"]["d"] > results[ctrl]["1"]["d"])
        for ctrl in (view+".archive", view+".rotate", view+".1"):
            tests[ctrl] = all(value(end, k) > value(ctrl, k) for k in (1, 4))
        checks[view] = tests
    return dict(passed=all(all(x.values()) for x in checks.values()), checks=checks)


def make_bank(q, key, pool):
    traces = [q.propose(key, i+1) for i in range(p.BATCHES)]
    return h.prepare(traces, key, pool)


def run(key):
    tic = perf_counter()
    source = start(["SHORTLIST.md", "PORTFOLIO.md", "PROBE.md"])
    q, writer = t.Tactics(), s.Writer()
    traces = [writer.propose(key, g+1) for g in range(s.STEPS)]
    with ProcessPoolExecutor(10) as pool:
        training = [make_bank(q, seed("instructor", key, g), pool) for g in range(s.STEPS)]
        ready = perf_counter()
        print("training offers", digest([training, traces]), flush=True)
        history = s.review(key, training, traces, pool)
        lock = dict(key=key, source=source, training=training, traces=traces,
                    history=history, charges=charges())
        learned = digest(lock)
        mid = perf_counter()
        print("frozen before reset", learned, flush=True)
        reset = [make_bank(q, seed("graduate", key, i), pool) for i in range(BUILDS)]
        systems = [graduates(history, training, bank) for bank in reset]
        bound = digest([learned, reset, systems])
        print("frozen before transfer", bound, flush=True)
        begin = perf_counter()
        query = []
        for i, bank in enumerate(reset):
            root = seed("shortlist", key, i)
            graphs = t.panel(root, WORLDS, True, pool)
            row = s.play(bank, graphs, root, systems[i], pool, ATTEMPTS)
            print("reset", i+1, row["starts"], row["checked"], flush=True)
            query.append(row)
    data = dict(plan=lock, freeze=learned, reset=reset, lock=bound, query=query, runtime=q.setup,
                seconds=dict(setup=ready-tic, school=mid-ready, reset=begin-mid, transfer=perf_counter()-begin))
    with (HERE/f"shortlist-{key}.json").open("x") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def recount(data):
    plan = data["plan"]
    assert digest(plan) == data["freeze"] and plan["charges"] == charges()
    history, training = plan["history"], plan["training"]
    assert len(training) == s.STEPS and len(data["reset"]) == BUILDS
    now = s.entrants()
    for g, (bank, trace, row) in enumerate(zip(training, plan["traces"], history, strict=True)):
        assert bank["key"] == seed("instructor", plan["key"], g)
        menus = s.contest(now, s.words(trace), g)
        costs = pt.recover(row["scores"], s.contestants(bank, menus), len(s.PRACTICE), 1)
        now, log = s.decide(now, menus, costs)
        assert digest(log) == digest(row["review"])
    systems = [graduates(history, training, bank) for bank in data["reset"]]
    assert digest([data["freeze"], data["reset"], systems]) == data["lock"]
    tables = []
    for i, (bank, config, row) in enumerate(zip(data["reset"], systems, data["query"], strict=True)):
        assert bank["key"] == seed("graduate", plan["key"], i)
        costs = pt.recover(row, config, WORLDS*len(t.RUNGS))
        tables.append({n: c <= config[n][1] for n, c in costs.items()})
    return tables, verdict(history, tables)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.check:
        run(args.seed)
    tables, decision = recount(json.loads((HERE/f"shortlist-{args.seed}.json").read_bytes()))
    hits = {name: np.vstack([tab[name] for tab in tables]) for name in tables[0]}
    for name, row in pt.summary(tables).items():
        print(name, hits[name].sum(), [round(v["mean"]*100, 3) for v in row.values()], row["1"]["d"])
    for view in s.VIEWS:
        for ctrl in ("G0", "pool", view+".archive"):
            print(view, ctrl, compare(hits[view+".6"], hits[ctrl]))
    print(decision)
