"""After training, remove the learned matcher before measuring downstream frontier gains."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

from . import fold, foundry as f, learn_index as learn, matcher_audit, motif, recursive_rules as rr
from . import teaching as t
from .domain import HERE, seed
from .offspring import start
from .pilot import digest


def install(policies, lesson):
    global systems, menu
    systems, menu = policies, lesson


def assess(task):
    key, root, r, i = task
    kind, graph, _ = f.monitor(root, r, i)
    cache, graded = {}, {}
    for name, (identity, policy) in systems.items():
        if policy.match(graph) is not None:
            raise ValueError("duplicate client")
        if identity not in cache:
            stats, trace, stream = Counter(), [], sha256()
            for k in range(16):
                draw = seed(key, "test", i, r, k)
                if name == "pool":
                    path, z, _ = f.solve(graph, policy, menu, 3*f.FUEL, draw, "full", stats)
                    stats["work"] += z
                    cost = z+1 if path else 0
                else:
                    path, cost = matcher_audit.judge(graph, policy, menu, draw,
                                                     "struct", fold.signature, stats)
                trace.append(cost)
                stream.update(repr(path).encode())
            cache[identity] = (trace, stats, stream.hexdigest())
        graded[name] = cache[identity]
    return dict(kind=kind, graph=f.fingerprint(graph), grades=graded)


def decision(results):
    def score(n, k="1", item="mean"):
        return results[n]["passes"][k][item]

    checks = {}
    for scheme in learn.ARMS:
        seq = ["g0"]+[scheme+f".g{j}" for j in range(2, 7)]
        last = seq[-1]
        rivals = (scheme+".static", "pool", "g0", "degree", "digest", "exact", "random", "offline")
        checks[scheme] = dict(up=sum(score(a) < score(b) for a, b in zip(seq, seq[1:])) >= 3,
                              kept=score(last, "16") >= score("g0", "16"),
                              later=all(score(last, k) > score(seq[2], k) for k in ("1", "4")),
                              better={n: all(score(last, k)-score(n, k) >= .02 for k in ("1", "4"))
                                      and score(last, item="d") > score(n, item="d") for n in rivals})
    return dict(checks=checks, passed=all(z["up"] and z["kept"] and z["later"]
                                         and all(z["better"].values()) for z in checks.values()))


def run(key, dest):
    tic = perf_counter()
    source = start(["BIT_TRANSFER.md"])
    teacher = t.Tactics()
    all_menus = [teacher.propose(key, k) for k in range(1, 14)]
    menu = [t.roster(s) for s in all_menus]
    writer = motif.Bits()
    when = {"setup": perf_counter()-tic}
    mid = perf_counter()
    old = list(f.layers(key))
    study = {}
    for regime in learn.ARMS:
        for name in ("live", "static"):
            actor = regime+"."+name
            study[actor] = learn.school(old, key, menu[:6], writer, regime, name == "live")
            print(actor, [z["count"] for z in study[actor]], study[actor][-1]["words"], flush=True)
    receipts = dict(teachers=study, menus=all_menus, problems=f.fingerprint(old))
    saved = digest(receipts)
    incoming = learn.exports(json.loads(json.dumps(study)), key)
    when["school"] = perf_counter()-mid
    mid = perf_counter()
    fresh, roots = learn.independent(key, old)
    models, log = learn.graduates(fresh, incoming, menu[6:12], seed(key, "transfer"))
    snapshot = dict(teach=saved, problems=f.fingerprint(fresh), origins=roots, histories=log)
    final = digest(snapshot)
    print("Frozen graduates", final, flush=True)
    when["reset"] = perf_counter()-mid
    mid = perf_counter()
    policies = {name: (log[name]["library"], lib) for name, lib in models.items()}
    policies["pool"] = ("pool", fold.Library())
    tasks = [(key, roots[i], r, i) for i in range(f.TEST) for r in f.RUNGS]
    with ProcessPoolExecutor(8, initializer=install, initargs=(policies, menu[-1])) as pool:
        monitor = list(pool.map(assess, tasks, chunksize=7))
    scores = rr.metrics(monitor)
    for name, z in scores.items():
        print(name, len(policies[name][1].facts), sum(z["hits"]),
              [round(v["mean"], 4) for v in z["passes"].values()], z["passes"]["1"]["d"])
    gate = decision(scores)
    print(gate)
    when["monitor"] = perf_counter()-mid
    when["total"] = perf_counter()-tic
    record = dict(source=source, seed=key, seconds=when, runtime=[teacher.setup, writer.setup],
                  record=receipts, reset=snapshot, lock=final, monitor=digest([x["graph"] for x in monitor]),
                  results=scores, decision=gate)
    with dest.open("x") as fd:
        json.dump(record, fd, allow_nan=False, separators=(",", ":"))
        fd.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    key = parser.parse_args().seed
    run(key, HERE/f"matcher-{key}.json")
