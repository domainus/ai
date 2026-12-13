"""Six public improvement visits and a one-way paired intervention on editor data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np

from .domain import HERE, seed
from .editing import Builder, SIZES, STEPS
from .induce import choices, duel, induce
from .offspring import Bench, N, TEST_BATCHES, panel, start, tokens
from .patches import Author, parents
from .pilot import ATTEMPTS, digest, gate, measure

ARMS = ("strong", "adaptive", "first", "static", "flat")
SHADOW = "paired"


def problem(key, writer):
    programs, trace = writer.write(key, "parent")
    return parents(programs, key), trace


def propose(state, arm):
    if arm in ("strong", "adaptive") or (arm == "first" and not state["adopted"]):
        return induce(state["memory"])
    return state["editor"]


def slate(arm, parent, donors, key, incumbent, challenger):
    if arm == "flat":
        return [parent]+donors, [False]*3
    return choices(parent, donors, key, incumbent, challenger)


def summarize_trial(programs, scores, flags, union):
    a, b = np.split(np.stack([scores[p][:, 0] for p in programs]), 2, axis=1)
    rows = np.concatenate([a, b], axis=1)
    tests = rows if union else a
    wins, bad = (tests == 0).sum(1).tolist(), tests.sum(1).tolist()
    i = max(range(len(programs)), key=lambda j: (wins[j], -bad[j]))
    return dict(scout=(a == 0).sum(1).tolist(), jury=(b == 0).sum(1).tolist(),
                credit=(10*(rows == 0)-np.minimum(rows, 6)).sum(1).tolist(),
                contest=flags, residual=bad, pick=i)


def initialize(base):
    return {a: dict(current=base, editor=(), memory=[], adopted=[], history=[])
            for a in ARMS+(SHADOW,)}


def fit_stage(state, arm, challenger, trials, data):
    election = duel([r["jury"] for r in data], [r["contest"] for r in data])
    if election["accept"]:
        state["editor"] = challenger
        state["adopted"].append(len(state["history"])+1)
    state["memory"].append([(code, q) for codes, r in zip(trials, data, strict=True)
                            for code, q in zip(codes, r["credit"], strict=True)])
    if arm != SHADOW:
        state["current"] = [codes[r["pick"]] for codes, r in zip(trials, data, strict=True)]
    state["history"].append(dict(contender=challenger, editor=state["editor"],
                                 election=election, trials=data, deployed=state["current"]))


def visit(bench, writer, key, states, g):
    contenders = {a: propose(row, a) for a, row in states.items()}
    states[SHADOW]["current"] = states["adaptive"]["current"]
    trace, trials, data = [], {a: [] for a in states}, {a: [] for a in states}
    for i in range(N):
        k = seed("experience", key, g, i)
        donors, record = writer.write(k, "donor")
        trace.append(record)
        options, flags = {}, {}
        for a, row in states.items():
            options[a], flags[a] = slate(a, row["current"][i], donors, k,
                                         row["editor"], contenders[a])
        graphs = panel(k, "scout", 3)+panel(k, "jury", 3)
        results = bench.run([p for entry in options.values() for p in entry], graphs, 1, "learn")
        for a in states:
            trials[a].append(options[a])
            data[a].append(summarize_trial(options[a], results, flags[a], a in ("strong", "flat")))
    for a, row in states.items():
        fit_stage(row, a, contenders[a], trials[a], data[a])
    return trace


def learn(bench, writer, key):
    base, initial = problem(seed("lineages", key), writer)
    states = initialize(base)
    draws = []
    for g in range(1, STEPS+1):
        clock = perf_counter()
        draws.append(visit(bench, writer, key, states, g))
        row = states["adaptive"]["history"][-1]
        print("visit", g, row["election"], row["editor"][:3], round(perf_counter()-clock, 1))
    history = {a: r["history"] for a, r in states.items()}
    final = {a: induce(states[a]["memory"]) for a in ("adaptive", SHADOW)}
    return dict(base=base, initial=initial, history=history, draws=draws, final=final)


def editors(discovery):
    live = discovery["history"]["adaptive"]
    return {"uniform": (), "flat": None,
            **{f"E{i}": row["editor"] for i, row in enumerate(live, 1)},
            **discovery["final"]}


def reset(bench, writer, key, rules):
    out = []
    for t in range(TEST_BATCHES):
        k = seed("experience-reset", key, t)
        base, trace = problem(k, writer)
        records = []
        for i, p in enumerate(base):
            ident = seed(k, i)
            donors, log = writer.write(ident, "donor")
            candidates = {a: slate(a, p, donors, ident, e, e)[0] for a, e in rules.items()}
            graphs = panel(ident, "reset", 6)
            stats = bench.run([code for s in candidates.values() for code in s], graphs, 1, "reset")
            scores = {c: (int((v == 0).sum()), -int(v.sum())) for c, v in stats.items()}
            scout = {a: [scores[c] for c in row] for a, row in candidates.items()}
            chosen = {a: max(s, key=scores.get) for a, s in candidates.items()}
            records.append(dict(trace=log, scout=scout, deployed=dict(parent=p, **chosen)))
        out.append(dict(initial=trace, records=records))
    return out


def observe(bench, key, groups, role):
    """Only called after both the main trajectories and all reset decisions are fixed."""
    counts = {}
    for i, cells in enumerate(groups):
        graphs = panel(seed("observe", key, role, i), "monitor", 6)
        table = bench.run([p for v in cells.values() for p in v], graphs, ATTEMPTS, role)
        hits = {p: (v == 0).sum(1).tolist() for p, v in table.items()}
        for label, policies in cells.items():
            counts.setdefault(label, []).extend(hits[p] for p in policies)
    return {a: dict(hits=data, passes=measure(data, SIZES), gap=0) for a, data in counts.items()}


def monitor(bench, key, live, resets):
    policies = {(a, g): p for a in ARMS for g, p in
                enumerate([live["base"]]+[r["deployed"] for r in live["history"][a]])}
    groups = [{a: v[i:i+2] for a, v in policies.items()} for i in range(0, N, 2)]
    scores = observe(bench, key, groups, "trajectory")
    paths = {a: [scores[a, g] for g in range(STEPS+1)] for a in ARMS}
    groups = [{name: [r["deployed"][name] for r in block["records"]]
               for name in block["records"][0]["deployed"]} for block in resets]
    return paths, observe(bench, key, groups, "intervention")


def decision(paths, resets, history, panels):
    accepted = [i for i, r in enumerate(history["adaptive"], 1) if r["election"]["accept"]]
    rows = {a: dict(metrics=m, history=[dict(changed_editor=bool(r["editor"]))
                                       for r in history[a]]) for a, m in paths.items()}
    ordinary = gate(rows, "changed_editor", active=True)

    def gap(a, b, k):
        return a["passes"][k]["mean"]-b["passes"][k]["mean"]

    first = f"E{accepted[0]}" if accepted else "uniform"
    last = f"E{STEPS}"
    diff = sum(z["deployed"][first] != z["deployed"][last]
               for batch in panels for z in batch["records"])
    a, f = paths["adaptive"][-1], paths["first"][-1]
    tests = dict(uses_two=sum(g < STEPS for g in accepted) >= 2,
                 live_d=a["passes"]["1"]["d"] > f["passes"]["1"]["d"],
                 live_keep=gap(a, f, "16") >= 0, reset_different=diff >= 3,
                 reset_keep=gap(resets[last], resets["uniform"], "16") >= 0)
    for k in ("1", "4"):
        tests["live_first"+k] = gap(a, f, k) >= .02
        tests["active_data"+k] = gap(resets["adaptive"], resets[SHADOW], k) > 0
        for start, label in [(first, "first"), ("uniform", "uniform")]:
            tests["reset_"+label+k] = gap(resets[last], resets[start], k) >= .02
    return dict(accepted=accepted, diff=diff, trajectory=ordinary, feedback=tests,
                passed=ordinary["passed"] and all(tests.values()))


def run(key, out):
    if out.exists():
        raise FileExistsError(out)
    clock = perf_counter()
    info = start({"EXPERIENCE.md"})
    writer, engine = Author(), Builder()
    with ThreadPoolExecutor(6) as pool:
        bench = Bench(engine, pool)
        main = learn(bench, writer, key)
        locked = digest(main)
        print("Frozen", locked)
        resets = reset(bench, writer, key, editors(main))
        assigned = digest(resets)
        print("Assigned", assigned)
        paths, transfer = monitor(bench, key, main, resets)
    checks = decision(paths, transfer, main["history"], resets)
    report = dict(seed=key, **info, runtime=writer.setup, main=main, reset=resets, paths=paths,
                  transfer=transfer, checks=checks, history_sha256=locked, reset_sha256=assigned,
                  per_arm=tokens(N*STEPS+1, 0), intervention=tokens(TEST_BATCHES*(N+1), 0),
                  cost=bench.cost, seconds=perf_counter()-clock)
    with out.open("x") as f:
        json.dump(report, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    for name, row in paths.items():
        print(name, [round(x["passes"]["1"]["mean"], 3) for x in row])
    for name, row in transfer.items():
        print(name, [round(x["mean"], 3) for x in row["passes"].values()])
    print(checks, round(report["seconds"], 1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=5501)
    k = cli.parse_args().seed
    run(k, HERE/f"experience-{k}.json")
