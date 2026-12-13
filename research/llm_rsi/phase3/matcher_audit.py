"""Measure the value of proof feedback against a static plan using the same proposals."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

from . import fold, foundry as f, preplan as p, recursive_rules as rr, teaching as t
from .domain import HERE, seed
from .pilot import digest

CODES = {"full": None, "one": None, "degree": p.degree, "struct": fold.signature}


def judge(g, lib, menu, key, name, code, stats):
    mode = "full" if name == "full" else "one"
    matcher = p.Matcher(code) if code else None
    proof, cost, deps = p.candidate(g, lib, menu, key, mode, stats, matcher)
    stats["work"] += cost
    stats["calls"] += len(deps)
    return proof, 1+cost if proof else 0


def active(agenda, menus, key, code):
    lib, stats, limits, traces = fold.Library(), Counter(), [0], []
    for j, group in enumerate(agenda):
        index = lib.prefix(len(lib.facts))
        for i, g in enumerate(group):
            path, z = judge(g, index, menus[j], seed(key, "search", j, i), "one", code, stats)
            if path and not lib.add(fold.Fact(g, path)):
                raise ValueError("duplicate")
            traces.append([z, f.fingerprint(path)])
        limits.append(len(lib.facts))
    return lib, dict(stats=stats, limits=limits, consumed=stats["work"], traces=traces)


def setup(arms, proposals):
    global systems, menu
    systems, menu = arms, proposals


def assess(client):
    key, r, i = client
    kind, graph, held = f.monitor(key, r, i)
    grades = {}
    for label, (lib, name, code) in systems.items():
        if lib.match(graph) is not None:
            raise ValueError("whole match")
        stats, trace, stream = Counter(), [], sha256()
        for j in range(16):
            proof, z = judge(graph, lib, menu, seed(key, "try", r, i, j), name, code, stats)
            trace.append(z)
            stream.update(repr(proof).encode())
        grades[label] = (trace, stats, stream.hexdigest())
    return dict(kind=kind, grades=grades, graphs=f.fingerprint((graph, held)))


def run(old, dst):
    tic = perf_counter()
    d = json.loads(old.read_bytes())
    key, h = d["seed"], d["history"]
    if d["frozen"] != digest(h):
        raise ValueError("history")
    agenda = list(f.layers(key))
    if f.fingerprint(agenda) != h["panels"]["practice"]:
        raise ValueError("practice")
    menus = [t.roster(z) for z in h["traces"]]
    arms, log = {}, {}
    for name, code in CODES.items():
        mode = "full" if name == "full" else "one"
        lib, record = p.plan(agenda, menus, key, mode, p.Matcher(code) if code else None)
        arms["fixed."+name] = lib, name, code
        log["fixed."+name] = record
        if code:
            lib, record = active(agenda, menus, key, code)
            arms["active."+name] = lib, name, code
            log["active."+name] = record
    for label, (lib, name, _) in arms.items():
        log[label]["library"] = f.fingerprint(lib.facts)
        print(label, log[label]["limits"], log[label].get("blocked"), flush=True)
    history = digest(log)
    monitor = [(key, r, i) for i in range(f.TEST) for r in f.RUNGS]
    with ProcessPoolExecutor(8, initializer=setup, initargs=(arms, menus[-1])) as pool:
        panel = list(pool.map(assess, monitor, chunksize=7))
    if d["graphs"] != digest([x["graphs"] for x in panel]):
        raise ValueError("changed monitor")
    results = rr.metrics(panel)
    for label, row in results.items():
        print(label, sum(row["hits"]), [round(v["mean"], 4) for v in row["passes"].values()],
              row["passes"]["1"]["d"], row["cost"])
    data = dict(key=key, source=sha256(old.read_bytes()).hexdigest(), recorded=history, study=log,
                results=results, seconds=perf_counter()-tic)
    with dst.open("x") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    run(HERE/"foundry-6401.json", HERE/"preplan-6401.json")
