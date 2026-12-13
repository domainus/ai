"""Can a learning procedure improve how its successors assign credit? Public Tier 1."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Lock
from time import perf_counter

import numpy as np

from . import programs as p
from .assembly import options
from .editor import START
from . import experience as e


class AuditedBuilder(e.Builder):
    """Count interpreter claims against whole witnesses before the normal fail-closed check."""
    def __init__(self):
        super().__init__()
        self.matrix = [[0, 0], [0, 0]]
        self.lock = Lock()

    def solve(self, graph, code, key, sweeps):
        bad, colors = super().solve(graph, code, key, sweeps)
        valid = (len(colors) == graph.n and set(colors) <= {0, 1, 2} and
                 not any(colors[u] == colors[v] for u, v in graph.edges))
        with self.lock:
            self.matrix[int(not bad)][int(valid)] += 1
        return bad, colors


def make(key, writer, bench, role, n):
    traces, errors = [], []
    for i in range(n):
        child = p.material(key, role, i)
        items, trace = writer.write(child, "donor")
        trials = options(child, items)
        panel = e.panel(child, "scout", 3)
        if role != "application":
            panel += e.panel(child, "jury", 3)
        raw = bench.run(trials, panel, 1, role)
        errors.append([raw[b][:, 0].tolist() for b in trials])
        traces.append(trace)
        if (i+1) % 6 == 0:
            print(role, i+1)
    return dict(traces=traces, errors=errors)


def decisions(key, history, data):
    fresh = p.Exercises(key, "application", data["application"])
    tests = p.Exercises(key, "teaching", data["teaching"])
    paths = {sig: {name: [fresh.deploy(q) for q in p.snapshots(path)]
                   for name, path in arms.items()} for sig, arms in history.items()}
    controls = dict(mixed=fresh.deploy(p.MIXED), blank=fresh.tie[:, 0].tolist(),
                    base=[36]*len(fresh.key))
    lessons, students = p.teach(key, history, tests, fresh)
    return dict(paths=paths, controls=controls, lessons=lessons,
                students_sha=e.digest(students)), fresh, students


def observe(key, bench, fresh, choices):
    monitor, other = [], []
    selected = [ids for arms in choices["paths"].values() for path in arms.values()
                for ids in path]+list(choices["controls"].values())
    for i, menu in enumerate(fresh.code):
        ids = sorted({v[i] for v in selected})
        programs = menu+[START]
        suite = e.panel(fresh.key[i], "monitor", 6)
        raw = bench.run([programs[j] for j in ids], suite, e.ATTEMPTS, "direct")
        monitor.append({str(j): (raw[programs[j]] == 0).sum(1).tolist() for j in ids})
        tasks = e.panel(p.material(key, "higher", i), "monitor", 2)
        sample = bench.run(menu, tasks, 1, "higher")
        other.append([int((sample[q] == 0).sum()) for q in menu])
        if (i+1) % 6 == 0:
            print("monitor", i+1)
    matrix = bench.engine.matrix
    if sum(map(sum, matrix)) != sum(c["runs"]*c["starts"] for c in bench.cost):
        raise ValueError("incomplete certificate counts")
    return dict(direct=monitor, higher=other, certificates=matrix)


def summary(history, choices, students, outputs):
    def rate(ids):
        counts = [row[str(j)] for row, j in zip(outputs["direct"], ids, strict=True)]
        return dict(hits=int(np.sum(counts)), passes=e.measure(counts, e.SIZES))

    controls = {label: rate(ids) for label, ids in choices["controls"].items()}
    higher = np.asarray(outputs["higher"])
    totals = higher[np.arange(len(higher)), np.asarray(students)].sum(-1)
    exact = int(totals.sum())
    rewards = {k: [int(payoff[l["pick"][k]]) for payoff, l in
                   zip(totals, choices["lessons"], strict=True)] for k in p.teachers(history)}
    starts = len(totals)*len(higher)*12
    checks, direct = {}, {}
    for sig, arms in choices["paths"].items():
        stats = {name: [rate(ids) for ids in path] for name, path in arms.items()}
        direct[sig] = stats
        live = stats["self"]
        record = history[sig]["self"]
        first = next((g for g, entry in enumerate(record, 1) if entry["winner"]), 0)
        end = live[-1]
        teacher = sum(rewards[f"{sig}/6"])
        test = dict(changed=any(x["proposals"] != y["proposals"]
                                for x, y in zip(record, history[sig]["static"], strict=True)),
                    rising=sum(x["hits"] < y["hits"] for x, y in zip(live, live[1:])) >= 3,
                    retained=end["passes"]["16"]["mean"] >= live[0]["passes"]["16"]["mean"],
                    valid=outputs["certificates"][1][0] == outputs["certificates"][0][1] == 0,
                    first=end["hits"] > stats["first"][-1]["hits"],
                    mixed=end["hits"] > controls["mixed"]["hits"],
                    base=end["hits"] > controls["base"]["hits"],
                    reset_initial=100*(teacher-sum(rewards[f"{sig}/0"])) >= starts,
                    reset_first=100*(teacher-sum(rewards[f"{sig}/{first}"])) >= starts,
                    reset_uniform=100*(36*teacher-exact) >= 36*starts)
        for kind in ("flat", "static"):
            ref = stats[kind][-1]["passes"]
            test[kind+"_d"] = end["passes"]["1"]["d"] > ref["1"]["d"]
            for k in ("1", "4"):
                test[kind+"_"+k] = end["passes"][k]["mean"]-ref[k]["mean"] >= .02
        checks[sig] = dict(first=first, tests=test, passed=all(test.values()))
    return dict(checks=checks, direct=direct, higher=rewards, uniform_sum=exact, starts=starts,
                controls=controls, passed=all(entry["passed"] for entry in checks.values()))


def recount(d):
    key, data = d["seed"], d["data"]
    history = p.discover(key, p.Exercises(key, "practice", data["practice"]))
    assert e.digest(history) == e.digest(d["history"])
    assert e.digest([data["practice"], history]) == d["frozen"]
    choice, _, students = decisions(key, history, data)
    assert e.digest(choice) == e.digest(d["choices"])
    assert e.digest([data, history, choice]) == d["fixed"]
    z = summary(history, choice, students, d["outputs"])
    assert z == d["result"]
    return z


def run(key):
    dest = e.HERE/f"relearn-{key}.json"
    if dest.exists():
        raise FileExistsError(dest)
    clock = perf_counter()
    info, writer = e.start({"ABSTRACTION.md"}), e.Author()
    with ThreadPoolExecutor(6) as pool:
        bench = e.Bench(AuditedBuilder(), pool)
        data = dict(practice=make(key, writer, bench, "practice", 36))
        history = p.discover(key, p.Exercises(key, "practice", data["practice"]))
        frozen = e.digest([data["practice"], history])
        print("frozen", frozen, round(perf_counter()-clock, 1))
        data["teaching"] = make(key, writer, bench, "teaching", 6)
        data["application"] = make(key, writer, bench, "application", 18)
        choice, fresh, students = decisions(key, history, data)
        fixed = e.digest([data, history, choice])
        print("fixed", fixed, round(perf_counter()-clock, 1))
        outputs = observe(key, bench, fresh, choice)
    result = summary(history, choice, students, outputs)
    record = dict(seed=key, **info, runtime=writer.setup, tokens=e.tokens(60, 0), data=data,
                  costs=bench.cost, history=history, choices=choice, outputs=outputs, result=result,
                  frozen=frozen, fixed=fixed, seconds=perf_counter()-clock)
    with dest.open("x") as f:
        print(json.dumps(record, separators=(",", ":"), sort_keys=True, allow_nan=False), file=f)
    print(result["checks"], round(record["seconds"], 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=5901)
    run(parser.parse_args().seed)
