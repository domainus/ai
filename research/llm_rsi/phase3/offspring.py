"""Public reset trial. Train editors on the children they actually return."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from time import perf_counter

from .domain import HERE, public_graph, seed
from .editing import Builder, SIZES, STEPS, compare
from .loop import SWEEPS, fitness
from .patches import Author, Cross, DELTA, SOLVER, WIDTHS, parents, request
from .pilot import ATTEMPTS, digest, measure
from .proposer import MODEL, TEMP

N = Author.batch
TEST_BATCHES = 2


def start(files):
    with (MODEL/"model.safetensors").open("rb") as f:
        weights = file_digest(f, "sha256").hexdigest()
    if weights != json.loads((HERE/"inventory.json").read_bytes())["model"]["weights_sha256"]:
        raise ValueError("wrong model")
    sources = {f.name: sha256(f.read_bytes()).hexdigest() for f in HERE.iterdir()
               if f.suffix in {".py", ".cpp"} or f.name in files}
    return dict(weights=weights, sources=sources, temperature=TEMP)


def panel(key, role, copies):
    return [public_graph(seed("offspring", key, role, i, n), n, role == "monitor")
            for i in range(copies) for n in SIZES]


def tokens(solver, editor):
    draws = N*(solver+editor)
    output = N*(solver*len(SOLVER)+editor*len(DELTA))
    return dict(draws=draws, padded=draws*Author.window, output=output,
                forwards=draws*(Author.window-1)+output)


class Bench:
    def __init__(self, engine, pool):
        self.engine, self.pool = engine, pool
        self.cost = []

    def run(self, programs, graphs, repeats, role):
        """Collapse identical programs only on the same problems and paired seeds."""
        clock = perf_counter()
        unique = list(dict.fromkeys(programs))
        raw = compare(self.engine, self.pool, unique, graphs, repeats)
        self.cost.append(dict(role=role, runs=len(unique), logical=len(programs),
                              starts=len(graphs)*repeats, scans=SWEEPS*sum(g.n for g in graphs)*repeats,
                              seconds=perf_counter()-clock))
        return dict(zip(unique, raw, strict=True))


def batch(writer, key):
    originals, a = writer.write(key, "parent")
    donors, b = writer.write(key, "donor")
    return parents(originals, key), donors, dict(parent=a, donor=b)


def candidates(base, donors, editors, key):
    all_slates = []
    for i, parent in enumerate(base):
        cross = Cross(parent, [donors[(i+j) % N] for j in range(len(WIDTHS))],
                      seed(key, "cross", i))
        all_slates.append([[parent, *cross.children(e)] for e in editors])
    return all_slates


def promote(bench, slates, graphs):
    flat = [s for row in slates for s in row]
    errors = bench.run([p for choices in flat for p in choices], graphs, 1, "scout")
    scores = dict(zip(errors, fitness(errors.values()), strict=True))
    records = [[[scores[p] for p in choices] for choices in row] for row in slates]
    winners = [[max(choices, key=scores.get) for choices in row] for row in slates]
    return winners, records


def practice(bench, writer, key):
    live, single, last, history = (), (), "no scores yet", []
    for g in range(1, STEPS+1):
        clock = perf_counter()
        k = seed(key, "practice", g)
        base, donors, trace = batch(writer, k)
        deltas, trace["editor"] = writer.write(k, "editor", request(live, last))
        rules = [live]+[live+d for d in deltas]+[single]+deltas
        slates = candidates(base, donors, rules, k)
        returned, scout = promote(bench, slates, panel(k, "scout", 3))
        jury = bench.run([p for row in returned for p in row], panel(k, "jury", 6), 2, "jury")
        hits = [[int((jury[p] == 0).sum()) for p in row] for row in returned]
        total = list(map(sum, zip(*hits, strict=True)))
        i = max(range(N+1), key=total.__getitem__)
        j = max(range(N+1, 2*(N+1)), key=total.__getitem__)
        last = ", ".join(f"{' '.join(d)} {total[z]-total[0]:+d}"
                         for z, d in enumerate(deltas, 1))
        live, single = rules[i], rules[j]
        history.append(dict(g=g, trace=trace, scout=scout, hits=hits, total=total, pick=[i, j],
                            live=live, single=single, seconds=perf_counter()-clock))
        print(g, "jury", total[0], "->", total[i], "live", live, "single", single,
              round(history[-1]["seconds"], 1))
    return history


def commit_tests(bench, writer, key, history):
    rules = [()]+[h["live"] for h in history]+[history[-1]["single"], None]
    batches = []
    for t in range(TEST_BATCHES):
        k = seed(key, "reset", t)
        base, donors, trace = batch(writer, k)
        slates = candidates(base, donors, rules, k)
        returned, scout = promote(bench, slates, panel(k, "scout", 6))
        deployed = [[p]+row for p, row in zip(base, returned, strict=True)]
        batches.append(dict(trace=trace, scout=scout, deployed=deployed))
    return batches


def summarize(batches, values, history):
    names = ["parent"]+[f"E{g}" for g in range(STEPS+1)]+["single", "flat"]
    metrics = {}
    for j, name in enumerate(names):
        hits = [row[j] for group in values for row in group]
        metrics[name] = dict(passes=measure(hits, SIZES),
                             classes=[measure(hits[k::3], SIZES) for k in range(3)],
                             counts=list(map(sum, hits)))
    changed = [h["g"] for h in history if h["pick"][0]]
    first = changed[0] if changed else 0
    edits = sum(row[1+first] != row[1+STEPS] for b in batches for row in b["deployed"])
    end = metrics[f"E{STEPS}"]["passes"]
    checks = dict(revised=len(changed) >= 2, changes=edits >= 3,
                  retention=end["16"]["mean"] >= metrics["E0"]["passes"]["16"]["mean"],
                  single=end["1"]["mean"] > metrics["single"]["passes"]["1"]["mean"])
    for label, g in [("uniform", 0), ("first", first)]:
        for k in ("1", "4"):
            checks[label+k] = end[k]["mean"]-metrics[f"E{g}"]["passes"][k]["mean"] >= .02
    return dict(metrics=metrics, changed=changed, different=edits, checks=checks,
                passed=all(checks.values()))


def score(bench, key, batches):
    results = []
    for t, batch_data in enumerate(batches):
        graphs = panel(seed(key, "reset", t), "monitor", 6)
        rows = batch_data["deployed"]
        stats = bench.run([p for row in rows for p in row], graphs, ATTEMPTS, "monitor")
        results.append([[(stats[p] == 0).sum(axis=1).tolist() for p in row] for row in rows])
    return results


def run(key, out):
    if out.exists():
        raise FileExistsError(out)
    clock = perf_counter()
    info = start({"OFFSPRING.md"})
    model, engine = Author(), Builder()
    with ThreadPoolExecutor(6) as pool:
        bench = Bench(engine, pool)
        history = practice(bench, model, key)
        lock = digest(history)
        print("Editor lock", lock)
        batches = commit_tests(bench, model, key, history)
        decision = digest(batches)
        print("Decision lock", decision)
        values = score(bench, key, batches)
    result = summarize(batches, values, history)
    report = dict(seed=key, **info, runtime=model.setup, history=history, batches=batches,
                  history_sha256=lock, decisions_sha256=decision, hits=values, result=result,
                  cost=bench.cost, discovery=tokens(2*STEPS, STEPS), reset=tokens(2*TEST_BATCHES, 0),
                  seconds=perf_counter()-clock)
    with out.open("x") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for name, row in result["metrics"].items():
        p = row["passes"]
        print(name, [round(x["mean"], 4) for x in p.values()], p["1"]["d"])
    print(result["checks"], round(report["seconds"], 1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=5401)
    k = cli.parse_args().seed
    run(k, HERE/f"offspring-{k}.json")
