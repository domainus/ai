"""Public self-application test, run once per seed. No model needed for recount."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
from time import perf_counter

import numpy as np

from . import experience as e, recursion as r
from .autosearch import FLAT, MIXED
from .landscape import programs


def material(key, role, i):
    return e.seed("selfplay", key, role, i)


def folders(key, writer, bench, role, count):
    traces, raw = [], []
    for i in range(count):
        child = material(key, role, i)
        _, trace = writer.write(child, "donor")
        traces.append(trace)
        cube = programs(r.parameters(child, trace, i))
        panel = e.panel(child, "scout", 3)
        if role != "application":
            panel += e.panel(child, "jury", 3)
        data = bench.run(cube, panel, 1, role)
        raw.append([data[p][:, 0].tolist() for p in cube])
        if (i+1) % r.PROJECTS == 0:
            print(role, i+1)
    return dict(traces=traces, errors=raw)


def decisions(key, histories, teach, new):
    exercises = r.Projects(key, "teaching", teach["errors"])
    tasks = r.Projects(key, "application", new["errors"])
    direct = r.direct(histories, tasks)
    lessons, students = r.teach(key, histories, exercises, tasks)
    return dict(direct=direct, mixed=tasks.choose(MIXED), lessons=lessons,
                students_sha=e.digest(students)), students


def observe(bench, key, new, choices):
    monitor, feedback = [], []
    applied = [line for arms in choices["direct"].values() for steps in arms.values()
               for line in steps]+[choices["mixed"]]
    for i, trace in enumerate(new["traces"]):
        child = material(key, "application", i)
        cube = programs(r.parameters(child, trace, i))
        indices = sorted({row[i] for row in applied})
        panel = e.panel(child, "monitor", 6)
        sample = bench.run([cube[j] for j in indices], panel, e.ATTEMPTS, "direct")
        monitor.append({str(j): (sample[cube[j]] == 0).sum(1).tolist() for j in indices})
        secondary = e.panel(material(key, "daughters", i), "monitor", 2)
        outcomes = bench.run(cube, secondary, 1, "daughters")
        feedback.append([int((outcomes[p] == 0).sum()) for p in cube])
        if (i+1) % r.PROJECTS == 0:
            print("monitor", i+1)
    return dict(direct=monitor, daughters=feedback)


def summarize(choices, history, students, outputs):
    def rate(indices):
        hits = [row[str(j)] for row, j in zip(outputs["direct"], indices, strict=True)]
        return dict(passes=e.measure(hits, e.SIZES), gap=0, hits=int(np.sum(hits)))

    daughter = np.asarray(outputs["daughters"])
    totals = daughter[np.arange(len(daughter)), np.asarray(students)].sum(-1)
    reference, practice = Fraction(0), Fraction(0)
    payoff = {k: [] for k in r.teachers(history)}
    for row, realized in zip(choices["lessons"], totals, strict=True):
        reference += r.random_mean(row["exercise"], realized)
        practice += r.random_mean(row["exercise"], row["exercise"])
        for k, trial in row["trials"].items():
            payoff[k].append(int(realized[trial["best"]]))
    counts = r.LESSONS*len(daughter)*12
    checks, paths = {}, {}
    for name, arms in choices["direct"].items():
        paths[name] = {arm: [rate(indices) for indices in path] for arm, path in arms.items()}
        hist = history[name]["self"]
        early = next((g for g, row in enumerate(hist, 1) if tuple(row["rule"]) != FLAT), 0)
        changed = any(s["update"]["points"] != f["update"]["points"] for s, f in
                      zip(hist, history[name]["static"], strict=True))
        series = paths[name]["self"]
        end = series[-1]
        last = sum(payoff[f"{name}/{r.GENERATIONS}"])
        origin = sum(payoff[f"{name}/{early}"])
        tests = dict(changed=changed, steps=sum(l["hits"] < u["hits"] for l, u in
                     zip(series, series[1:])) >= 3,
                     retained=end["passes"]["16"]["mean"] >= series[0]["passes"]["16"]["mean"],
                     exact=all(v["gap"] == 0 for v in series),
                     teacher_first=100*(last-origin) >= counts,
                     teacher_random=100*(last-reference) >= counts)
        for other in ("flat", "static", "first"):
            ref = paths[name][other][-1]
            tests[other+"_higher"] = end["hits"] > ref["hits"]
            if other != "first":
                tests[other+"_d"] = end["passes"]["1"]["d"] > ref["passes"]["1"]["d"]
                for k in ("1", "4"):
                    tests[other+"_"+k] = end["passes"][k]["mean"]-ref["passes"][k]["mean"] >= .02
        checks[name] = dict(first=early, checks=tests, passed=all(tests.values()))
    return dict(direct=paths, mixed=rate(choices["mixed"]), scores=payoff, checks=checks,
                expected=str(reference), expected_training=str(practice), starts=counts,
                passed=all(v["passed"] for v in checks.values()))


def recount(record):
    key, data = record["seed"], record["data"]
    for role, b in data.items():
        for i, trace in enumerate(b["traces"]):
            assert len(set(programs(r.parameters(material(key, role, i), trace, i)))) == 64
    history = r.paths(key, r.Projects(key, "practice", data["practice"]["errors"]))
    assert e.digest(history) == e.digest(record["history"])
    assert e.digest([data["practice"], history]) == record["frozen"]
    choices, students = decisions(key, history, data["teaching"], data["application"])
    assert e.digest(choices) == e.digest(record["choices"])
    assert e.digest([data, history, choices]) == record["fixed"]
    result = summarize(choices, history, students, record["outputs"])
    assert result == record["result"]
    return result


def run(key):
    dest = e.HERE/f"selfplay-{key}.json"
    if dest.exists():
        raise FileExistsError(dest)
    clock = perf_counter()
    info, writer = e.start({"RECURSE.md"}), e.Author()
    with ThreadPoolExecutor(6) as pool:
        bench = e.Bench(e.Builder(), pool)
        data = dict(practice=folders(key, writer, bench, "practice", 36))
        history = r.paths(key, r.Projects(key, "practice", data["practice"]["errors"]))
        frozen = e.digest([data["practice"], history])
        print("fixed programs", frozen, round(perf_counter()-clock, 1))
        data["teaching"] = folders(key, writer, bench, "teaching", 6)
        data["application"] = folders(key, writer, bench, "application", 18)
        choices, students = decisions(key, history, data["teaching"], data["application"])
        fixed = e.digest([data, history, choices])
        print("fixed decisions", fixed, round(perf_counter()-clock, 1))
        outputs = observe(bench, key, data["application"], choices)
    result = summarize(choices, history, students, outputs)
    record = dict(seed=key, **info, runtime=writer.setup, tokens=e.tokens(60, 0), data=data,
                  costs=bench.cost, history=history, choices=choices, outputs=outputs, result=result,
                  frozen=frozen, fixed=fixed, seconds=perf_counter()-clock)
    with dest.open("x") as f:
        print(json.dumps(record, separators=(",", ":"), sort_keys=True, allow_nan=False), file=f)
    print(result["checks"], round(record["seconds"], 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=5801)
    run(parser.parse_args().seed)
