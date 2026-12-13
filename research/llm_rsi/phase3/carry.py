"""Two new courses for fixed, previously exported matching tests."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import prod
from time import perf_counter

from . import collision as c, fold, foundry as f, index_transfer as trial, learn_index as l
from . import motif as m, preplan as p, recursive_rules as rr, teaching as t
from .domain import HERE, seed
from .pilot import digest


def independent_ties(key, roles, course, menus):
    labels = {a: b for a, b in roles.items() if isinstance(b, m.Sketch)}
    index = p.Plan()
    stats = Counter()
    grid = []
    for j, group in enumerate(course):
        for i, graph in enumerate(group):
            grid.append(c.probabilities(graph, index, menus[j], seed(key, "search", j, i),
                                        tuple(labels.values()), stats))
        for g in group:
            index.assume(g)
    if len(index.facts) != len(grid):
        raise ValueError("need distinct rows")
    values = {}
    for name, row in zip(labels, zip(*grid, strict=True), strict=True):
        values[name] = dict(all=str(prod(row)), misses=str(sum(1-q for q in row)),
                            failed=[[j, str(q)] for j, q in enumerate(row) if q < 1])
    return dict(prob=values, overhead=stats)


def transplant(key, rules, past, menus):
    tic = perf_counter()
    course, origins = l.independent(key, past, distinct=True)
    root = seed(key, "transfer")
    libs, training = l.graduates(course, rules, menus, root)
    fair = independent_ties(root, rules, course, menus)
    state = dict(key=key, training=training, roots=origins, practice=f.fingerprint(course), fair=fair)
    locked = digest(state)
    print(key, "frozen", locked, flush=True)
    policies = {name: (training[name]["library"], model) for name, model in libs.items()}
    policies["pool"] = ("pool", fold.Library())
    tasks = [(key, origins[i], r, i) for i in range(f.TEST) for r in f.RUNGS]
    with ProcessPoolExecutor(8, initializer=trial.install, initargs=(policies, menus[-1])) as pool:
        clients = list(pool.map(trial.assess, tasks, chunksize=len(f.RUNGS)))
    results = rr.metrics(clients)
    for name, z in results.items():
        print(name, len(policies[name][1].facts), sum(z["hits"]), z["passes"]["1"]["d"],
              fair["prob"].get(name, {}).get("all"), flush=True)
    return dict(snapshot=state, freeze=locked, results=results, seconds=perf_counter()-tic,
                monitor=digest([z["graph"] for z in clients]))


def run(file):
    raw = (HERE/"matcher-6402.json").read_bytes()
    source = json.loads(raw)
    menus, previous = c.school(6402, source)
    menus.append(t.roster(source["record"]["menus"][-1]))
    past = list(f.layers(6402))+previous
    programs = l.exports(source["record"]["teachers"], 6402)
    roles = {s: programs[s] for s in ("g0", "exact", "degree", "digest", "random", "strong.g6",
                                       "one.g4", "one.g5", "one.g6", "one.static")}
    roles["delayed.g5"] = m.Sketch(roles["one.static"].words[:4])
    print("locked tests", roles["one.g5"], roles["delayed.g5"], flush=True)
    data = [transplant(key, roles, past, menus) for key in (6403, 6404)]
    with file.open("x") as stream:
        json.dump(dict(teacher=sha256(raw).hexdigest(), courses=data), stream,
                  separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    run(HERE/"carry-6402.json")
