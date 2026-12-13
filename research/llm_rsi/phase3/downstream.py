"""An updater learns the reward used to evaluate further updates."""
import argparse
import json
from time import perf_counter

import numpy as np

from . import autodidact as u, clash, credit as c, explain, intervene, offspring
from . import self_update as s, typed
from .domain import HERE, seed
from .pilot import digest

ARMS = ("self", "static", "first", "flat", "mean", "rotated")
SLOTS = 2
REPEATS = 4


def lesson(key, n, offers):
    rows = {r: [] for r in s.REGIMES}
    records = []
    for i in range(n):
        task = intervene.build(seed(key, i))
        x = clash.expand(clash.signals(task), offers)
        main = task.test("main", s.DEV, REPEATS, u.CAP)
        other = np.empty((2, REPEATS, len(x)), dtype=int)
        for j, (style, q, deg) in enumerate([("P", 9, 3), ("H", 10, 2)]):
            for h in range(REPEATS):
                graph = task.school
                host = typed.host(graph.graph, graph.special, seed(key, i, j, h), q*deg, deg, style)
                wins, trace, _, _ = explain.search(host, task.orders, [intervene.MODE]*len(x), u.CAP)
                other[j, h] = np.where(wins, trace.sum(1), u.CAP+1)
        for r, m in s.REGIMES.items():
            rows[r].append((x, c.tests(main, other, m)))
        records.append(digest([x.tolist(), main.tolist(), other.tolist()]))
    return rows, digest(records)


def batch(key, offers):
    inputs, slates = [], {r: [] for r in s.REGIMES}
    for i in range(SLOTS):
        a, train = lesson(seed(key, "learn", i), s.PRACTICE, offers)
        b, test = lesson(seed(key, "assess", i), s.TEACH, offers)
        inputs.append([train, test])
        for r in slates:
            slates[r].extend(c.compose(a[r], b[r]))
    return slates, inputs


def evolve(rounds):
    w = dict.fromkeys(ARMS, c.START)
    initial, archive, log = c.START, [], []
    for i, data in enumerate(rounds):
        archive.extend(data)
        history = {}
        for name, state in w.items():
            points = archive if name == "flat" else c.rotate(data) if name == "rotated" else data
            parent = c.START if name == "flat" else state
            actor = dict(first=initial, static=c.START, flat=c.START, mean=c.MEAN).get(name, state)
            w[name], history[name] = c.move(points, parent, actor)
        if i == 0:
            initial = w["self"]
        log.append(history)
    if any(log[0][arm] != log[0]["self"] for arm in ("static", "first", "flat")):
        raise ValueError("initial action mismatch")
    if log[1]["self"] != log[1]["first"]:
        raise ValueError("second action mismatch")
    return log


def actors(log):
    return dict(g0=c.START, equal=c.MEAN, **{a: np.array(log[-1][a]["after"]) for a in ARMS[1:]},
                **{f"self{j}": np.array(t["self"]["after"]) for j, t in enumerate(log, 1)})


def course(key, trace, logs):
    offers = trace["raw"]
    slates, panels = batch(seed(key, "blank"), offers)
    practice, inputs = lesson(seed(key, "fresh"), s.PRACTICE, offers)
    pupils, teachers = {}, {}
    for r, history in logs.items():
        base = actors(history)
        reset = {name: c.blank(slates[r], t) for name, t in base.items()}
        teachers[r] = {k: t.tolist() for k, t in reset.items()}
        results = c.fit(practice[r])
        for group, values in [("direct", base), ("double", reset)]:
            for name, teacher in values.items():
                pupils[f"{r}-{group}-{name}"] = results @ teacher
    audit = dict(draw=trace, lessons=panels, fresh=inputs, reset=teachers,
                 students={k: w.tolist() for k, w in pupils.items()})
    return pupils, audit


def targets(key, pupils, trace):
    panel = []
    weights = np.stack(list(pupils.values()))
    for i in range(s.EXAM):
        task = intervene.build(seed(key, i), True)
        raw = clash.signals(task)
        x = clash.expand(raw, trace["raw"])
        picks = (x @ weights.T).argmax(0).tolist()
        simple = int(raw[:, 0].argmax())
        panel.append((task, picks+[clash.fast(raw), simple, simple]))
    return panel


def check(rows, prefix):
    def value(name, k="1", field="mean"):
        key = name if name in ("fast", "simple", "extra") else prefix+name
        return rows[key]["passes"][k][field]
    curve = [value("g0")]+[value(f"self{g}") for g in range(1, s.STEPS+1)]
    result = dict(growth=sum(x < y for x, y in zip(curve, curve[1:])) >= 3,
                  retained=value("self6", "16") >= value("g0", "16"))
    for name in ("g0", "equal", *ARMS[1:], "fast", "simple", "extra"):
        result[name] = (all(value("self6", k)-value(name, k) >= .02 for k in ("1", "4"))
                        and value("self6", "1", "d") > value(name, "1", "d"))
    return result


def run(key):
    start = perf_counter()
    config = offspring.start(["CREDIT.md"])
    author = clash.Ideas()
    offers, training = [], []
    for g in range(1, s.STEPS+1):
        draw = author.propose(key, g)
        slates, inputs = batch(seed(key, "develop", g), draw["raw"])
        offers.append(dict(draw=draw, inputs=inputs))
        training.append(slates)
        print("lessons", g, flush=True)
    logs = {r: evolve([panel[r] for panel in training]) for r in s.REGIMES}
    frozen = digest([offers, logs])
    cohorts = [course(seed(key, "course", j), author.propose(seed(key, "new", j), 0), logs)
               for j in range(s.BLOCKS)]
    courses = [q for _, q in cohorts]
    lock = digest(courses)
    print("fixed", frozen, lock, flush=True)
    panels = [(dict.fromkeys([*pupils, "fast"]), targets(seed(key, "exit", j), pupils, record["draw"]))
              for j, (pupils, record) in enumerate(cohorts)]
    result = s.exam(panels)
    result["order"] = list(result["results"])
    checks = {r+"-"+g: check(result["results"], r+"-"+g+"-")
              for r in s.REGIMES for g in ("direct", "double")}
    return dict(key=key, config=config, offers=offers, logs=logs, history=frozen,
                setup=author.setup, courses=courses, lock=lock, results=result, checks=checks,
                seconds=perf_counter()-start)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--seed", type=int, required=True)
    key = args.parse_args().seed
    dest = HERE/f"credit-{key}.json"
    if dest.exists():
        raise FileExistsError(dest)
    report = run(key)
    with dest.open("x") as fh:
        print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False), file=fh)
    for k, row in report["checks"].items():
        print(k, row)
