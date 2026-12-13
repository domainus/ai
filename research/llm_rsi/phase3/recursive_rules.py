"""Each checked refutation can change the next proof search. Public tasks only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from random import Random
from time import perf_counter

import numpy as np

from . import fold, foundry as f, obstruction as o, teaching as t
from .domain import HERE, seed
from .offspring import start
from .pilot import digest, measure


def lesson_panel(key):
    return [o.shuffle(f.student_goal(key, r, i).g, Random(seed(key, "shuffle", r, i)))
            for i in range(f.TEST) for r in f.RUNGS]


def produce(key, menus):
    agenda = list(f.layers(key))
    applications = lesson_panel(key)
    logs, learners, diagnostics = {}, {}, {}
    for mode in f.ROUTES:
        actors = {}
        for name, stop in (("static", 0), ("first", 1), ("third", 3),
                           ("bank", 0), ("hand", 6), ("self", 6)):
            tic = perf_counter()
            label = mode+"."+name
            bank = [f.HAND]*6 if name == "hand" else menus[:6]
            policy, row = f.study(agenda, bank, key, mode, stop, name == "bank")
            row["seconds"] = perf_counter()-tic
            logs[label] = row
            actors[name] = policy
            print(label, row["limits"], row["consumed"], flush=True)
            if name == "self":
                for i, limit in enumerate(row["limits"][:-1]):
                    actors[f"g{i}"] = policy.prefix(limit)

        for name, lib in actors.items():
            label = mode+"."+name
            learners[label] = (lib, mode, False, name == "hand", f.FUEL)
            if name in ("hand", "g2", "g4", "g5"):
                continue
            tic = perf_counter()
            new, stats = f.students(key, lib, menus[6], mode, applications)
            diagnostics[label] = dict(**stats, seconds=perf_counter()-tic)
            learners["reset."+label] = (new, mode, True, False, f.FUEL)
    learners["pool"] = (fold.Library(), "full", False, False, 2*f.FUEL)
    signatures = {a: f.fingerprint(x.facts) for a, (x, *_) in learners.items()}
    limits = dict(practice=f.fingerprint(agenda), transfer_lessons=f.fingerprint(applications))
    return learners, dict(study=logs, graduates=diagnostics, library=signatures, panels=limits)


def install(systems, menu, inventory):
    global deployed, tactics, practice
    deployed, tactics = systems, menu
    practice = inventory


def exposure(graph, inventory):
    """Independent descriptive stratum against *all* candidates, even unproved ones."""
    pool = [(fold.signature(h), h) for h in inventory]

    def matches(part):
        stamp = fold.signature(part)
        return [i for i, (sig, h) in enumerate(pool)
                if sig == stamp and fold.align(part, h) is not None]

    if matches(graph):
        raise ValueError("repeated whole task")
    return sorted({i for _, l, r in fold.partitions(graph) for p in (l, r) for i in matches(p)})


def score(task):
    key, r, i = task
    kind, direct, held = f.monitor(key, r, i)
    available = exposure(direct, practice)
    if kind == "attached" and r <= f.STEPS and (r-1)*f.LINES+i not in available:
        raise ValueError("missed generating premise")
    grades = {}
    for label, (lib, regime, reset, hand, cap) in deployed.items():
        graph = held if reset else direct
        if lib.match(graph) is not None:
            raise ValueError("monitor request already in library")
        stream = sha256()
        trace = []
        stats = Counter()
        for k in range(16):
            code, spent, used = f.solve(graph, lib, f.HAND if hand else tactics, cap,
                                        seed(key, "try", r, i, k), regime, stats)
            stream.update(repr(code).encode())
            trace.append(0 if code is None else spent+1)
            stats["work"] += spent
            stats["calls"] += len(used)
        grades[label] = (trace, stats, stream.hexdigest())
    if not available:
        first = grades["full.g0"][::2]
        if any(grades[name][::2] != first for name, (_, _, reset, hand, cap) in deployed.items()
               if not reset and not hand and cap == f.FUEL):
            raise ValueError("direct effect without a possible call")
    return dict(kind=kind, graphs=f.fingerprint((direct, held)), grades=grades, overlap=available)


def metrics(panel):
    kinds = [row["kind"] for row in panel]
    summary = {}
    for name in panel[0]["grades"]:
        raw = [row["grades"][name] for row in panel]
        paths = np.array([a[0] for a in raw], dtype=np.uint8)
        hits = (paths > 0).sum(axis=1)
        cost = sum((a[1] for a in raw), Counter())
        by_kind = ({"recombined": int(hits.sum())} if name.startswith("reset.") else
                   {kind: int(hits[np.array(kinds) == kind].sum()) for kind in f.KINDS})
        summary[name] = dict(hits=hits.tolist(), attempts=paths.tobytes().hex(), cost=cost, gap=0,
                             passes=measure(hits, f.RUNGS), totals=by_kind,
                             proof_hash=digest([a[2] for a in raw]))
    return summary


def gate(results):
    checks = {}
    for mode in f.ROUTES:
        def value(name, k="1", key="mean"):
            return results[name]["passes"][k][key]

        def win(a, b, delta):
            return all(value(a, k) > value(b, k) and value(a, k)-value(b, k) >= delta for k in ("1", "4"))

        seq = [f"{mode}.g{n}" for n in range(f.STEPS)]+[f"{mode}.self"]
        last = seq[-1]
        checks[mode] = dict(
            up=sum(value(a) < value(b) for a, b in zip(seq, seq[1:])) >= 3,
            retain=value(last, "16") >= value(seq[0], "16"),
            controls=all(win(last, b, .02) and value(last, key="d") > value(b, key="d")
                         for b in ("pool", mode+".static")),
            later=all(win(last, mode+"."+b, 0) for b in ("first", "third", "bank")),
            reset=all(win("reset."+last, f"reset.{mode}."+b, 0)
                      for b in ("g0", "g1", "static", "first", "third", "bank")),
            certified=all(z["gap"] == 0 for z in results.values()))
    return dict(checks=checks, passed=all(all(row.values()) for row in checks.values()))


def run(key, out):
    tic = perf_counter()
    source = start(["FOUNDRY.md"])
    writer = t.Tactics()
    traces = [writer.propose(key, g) for g in range(1, 9)]
    seconds = {"model": perf_counter()-tic}
    menus = [t.roster(z) for z in traces]
    mid = perf_counter()
    systems, history = produce(key, menus)
    seconds["prepare"] = perf_counter()-mid
    history["traces"] = traces
    locked = digest(history)
    print("Frozen", locked, flush=True)
    mid = perf_counter()
    tasks = [(key, r, i) for i in range(f.TEST) for r in f.RUNGS]
    inventory = [g for row in f.layers(key) for g in row]
    with ProcessPoolExecutor(8, initializer=install, initargs=(systems, menus[-1], inventory)) as pool:
        panel = list(pool.map(score, tasks, chunksize=len(f.RUNGS)))
    summary = metrics(panel)
    seconds["transfer"] = perf_counter()-mid
    for name, result in summary.items():
        print(name, sum(result["hits"]), [round(p["mean"], 4) for p in result["passes"].values()],
              result["passes"]["1"]["d"], list(result["totals"].values()))
    decision = gate(summary)
    print(decision, flush=True)
    seconds["total"] = perf_counter()-tic
    record = dict(source=source, seed=key, runtime=writer.setup, seconds=seconds, frozen=locked,
                  history=history, graphs=digest([a["graphs"] for a in panel]),
                  conditions=[a["kind"] for a in panel], overlap=[a["overlap"] for a in panel],
                  results=summary, decision=decision)
    with out.open("x") as stream:
        json.dump(record, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int)
    root = parser.parse_args().seed
    run(root, HERE/f"foundry-{root}.json")
