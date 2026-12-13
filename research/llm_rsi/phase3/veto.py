"""Public intervention on the incumbent slot. Replay saved outcomes by context."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import experience as e
from .recount_experience import decode, recount


def previous(main, arm, g):
    return main["base"] if g == 1 else main["history"][arm][g-2]["deployed"]


def menu(key, main, arm, g, i, donors):
    editor = main["history"][arm][g-2]["editor"] if g > 1 else ()
    contender = main["history"][arm][g-1]["contender"]
    parent = tuple(previous(main, arm, g)[i])
    return e.slate(arm, parent, donors, key, editor, contender)[0]


def trial(bench, main, g, i, key, donors, codes, flags):
    # These three arms use the same scout-only residual tie breaker.
    saved = {}
    fields = ("scout", "jury", "credit", "residual")
    for name in ("adaptive", "first", "static"):
        r = main["history"][name][g-1]["trials"][i]
        for j, code in enumerate(menu(key, main, name, g, i, donors)):
            saved[code] = [r[f][j] for f in fields]
    missing = list(dict.fromkeys(p for p in codes if p not in saved))
    if missing:
        graphs = e.panel(key, "scout", 3)+e.panel(key, "jury", 3)
        results = bench.run(missing, graphs, 1, "marginal")
        fresh = e.summarize_trial(missing, results, [], False)
        for j, code in enumerate(missing):
            saved[code] = [fresh[f][j] for f in fields]
    row = {f: [saved[c][j] for c in codes] for j, f in enumerate(fields)}
    pick = max(range(len(codes)), key=lambda j: (row["scout"][j], -row["residual"][j]))
    return dict(**row, contest=flags, pick=pick)


def branch(bench, r):
    main = r["main"]
    state = e.initialize(list(map(tuple, main["base"])))["adaptive"]
    for g, prompts in enumerate(main["draws"], 1):
        old = state["editor"]
        new = e.propose(state, "adaptive")
        trials, stats = [], []
        for i, prompt in enumerate(prompts):
            key = e.seed("experience", r["seed"], g, i)
            donors = decode(prompt)
            codes, flags = e.slate("adaptive", state["current"][i], donors, key, old, new)
            trials.append(codes)
            stats.append(trial(bench, main, g, i, key, donors, codes, flags))
        e.fit_stage(state, "adaptive", new, trials, stats)
        applied = state["history"][-1]
        if len(state["adopted"]) > 1:
            state["adopted"].pop()
            state["editor"] = applied["editor"] = old
        applied["promoted"] = state["adopted"] == [g]
        # Up to the second adoption, actual trials and picks have to be identical.
        if sum(v < g for v in r["checks"]["accepted"]) < 2:
            assert applied["trials"] == main["history"]["adaptive"][g-1]["trials"]
    return state["history"]


def endpoint(bench, r, solvers):
    hits = []
    for i in range(0, e.N, 2):
        saved = {}
        for a in e.ARMS:
            for g, row in enumerate(r["paths"][a], 1):
                for j in (i, i+1):
                    saved[tuple(previous(r["main"], a, g)[j])] = row["hits"][j]
        policies = solvers[i:i+2]
        missing = [p for p in policies if p not in saved]
        if missing:
            graphs = e.panel(e.seed("observe", r["seed"], "trajectory", i//2), "monitor", 6)
            for p, values in bench.run(missing, graphs, e.ATTEMPTS, "endpoint").items():
                saved[p] = (values == 0).sum(1).tolist()
        hits.extend(saved[p] for p in policies)
    return dict(hits=hits, passes=e.measure(hits, e.SIZES), gap=0)


def contrast(x, y):
    delta = np.asarray(x["hits"])-np.asarray(y["hits"])
    return dict(net=int(delta.sum()), lineages=delta.sum(1).tolist(),
                rates={k: v["mean"]-y["passes"][k]["mean"] for k, v in x["passes"].items()})


def run(report):
    out = report.with_name(report.name.replace("experience", "veto"))
    if out.exists():
        raise FileExistsError(out)
    raw = report.read_bytes()
    r = json.loads(raw)
    recount(r)
    clock = perf_counter()
    with ThreadPoolExecutor(6) as pool:
        bench = e.Bench(e.Builder(), pool)
        history = branch(bench, r)
        lock = e.digest(history)
        end = endpoint(bench, r, history[-1]["deployed"])
    effects = dict(promote=contrast(r["paths"]["adaptive"][-1], end),
                   propose=contrast(end, r["paths"]["first"][-1]))
    record = dict(source=sha256(raw).hexdigest(), branch=history, lock=lock, end=end,
                  extra=bench.cost, seconds=perf_counter()-clock, effects=effects)
    with out.open("x") as f:
        json.dump(record, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(report.name, effects, end["passes"]["1"]["d"], round(record["seconds"], 2))


if __name__ == "__main__":
    for file in sorted(e.HERE.glob("experience-*.json")):
        if not file.with_name(file.name.replace("experience", "veto")).exists():
            run(file)
