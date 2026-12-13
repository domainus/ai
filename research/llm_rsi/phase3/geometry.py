"""Exact small-cube limits and public diagnostics. No additional model or graph calls."""

from collections import Counter
from fractions import Fraction
import json
from math import comb

import numpy as np

from . import autosearch as a, recursion as r, selfplay as s

PACK = (0, 7, 25, 30, 42, 45, 51)


def packings():
    def expand(prefix, offers):
        if len(prefix) == len(PACK):
            yield prefix
            return
        for k, x in enumerate(offers):
            if len(offers)-k < len(PACK)-len(prefix):
                break
            valid = [i for i in offers[k+1:] if (i ^ x).bit_count() >= 3]
            yield from expand((*prefix, x), valid)
    yield from expand((0,), [i for i in range(64) if i.bit_count() >= 3])


def coefficient():
    tail = Fraction()
    for d in range(6):
        ball = sum(comb(6, i) for i in range(d+1))
        tail += Fraction((64-ball)*comb(63-ball, 6), 64*comb(63, 6))
    return tail


def sweep(values):
    best, tested = 0, [0]
    for j in range(a.BITS):
        trial = best | (1 << j)
        tested.append(trial)
        if values[trial] > values[best]:
            best = trial
    return tested


def optimum(values, points):
    return max(points, key=values.__getitem__)


def feasible(values, m=6):
    """Possible winners with a compulsory first incumbent and m distinct further probes."""
    if not 0 <= m < len(values):
        raise ValueError("probe count")
    return [i for i, v in enumerate(values) if (i == 0 or (m and v > values[0]))
            and sum(x <= v for x in values[1:]) >= m]


def credit(values, payoffs, points):
    if len(points) != len(set(points)) or points[0] != 0:
        raise ValueError("invalid prefix")
    def expected(prefix):
        ids = [optimum(values, prefix)]+[j for j in range(len(values)) if j not in prefix]
        return r.random_mean([values[j] for j in ids], [payoffs[j] for j in ids],
                             len(points)-len(prefix))

    levels = [expected(points[:i]) for i in range(1, len(points)+1)]
    return [b-c for c, b in zip(levels, levels[1:])]


def changes(values):
    n = len(values)
    reversals = 0
    for j in range(a.BITS):
        effects = [int(values[i | (1 << j)])-int(values[i])
                   for i in range(n) if not i & (1 << j)]
        reversals += int(min(effects) < 0 < max(effects))
    return reversals


def intervene(d):
    """One-step controller substitution at the same Self states. No shifted evaluation."""
    key = d["seed"]
    projects = r.Projects(key, "practice", d["data"]["practice"]["errors"])
    out = {}
    for sig, jury in r.JURIES.items():
        path = d["history"][sig]["self"]
        first = a.FLAT
        rows = []
        for g, (p, row) in enumerate(zip(r.snapshots(path)[:-1], path, strict=True), 1):
            build = (key, "live", g)
            donor = a.alternatives(build, p)
            def score(j):
                return projects.grade(a.combine(p, donor, j), g*r.PROJECTS, jury)

            logs = {name: a.search(kernel, a.orders(build), score)
                    for name, kernel in (("self", p), ("static", a.FLAT), ("first", first))}
            assert logs["self"] == row["update"]
            if tuple(row["rule"]) != p and first == a.FLAT:
                first = tuple(row["rule"])
            rows.append({name: dict(best=trial["best"], reward=max(trial["values"]),
                                    changed=trial["points"] != logs["self"]["points"])
                         for name, trial in logs.items()})
        out[sig] = rows
    return out


def tables(record):
    data = record["data"]
    choices, students = s.decisions(record["seed"], record["history"],
                                    data["teaching"], data["application"])
    assert s.e.digest(choices) == s.e.digest(record["choices"])
    daughter = np.asarray(record["outputs"]["daughters"])
    totals = daughter[np.arange(len(daughter)), np.asarray(students)].sum(-1)
    return [(l["exercise"], list(map(int, y)), l["trials"])
            for l, y in zip(choices["lessons"], totals, strict=True)]


def analyze(record):
    menus = tables(record)
    rows = {}
    for name, col in [("exercise", 0), ("application", 1)]:
        scores = Counter()
        effects = {sig: [Fraction()]*6 for sig in r.JURIES}
        for row in menus:
            exercise, utility, trials = row[0], row[col], row[2]
            scores["random"] += r.random_mean(exercise, utility)
            scores["reversals"] += changes(utility)
            scores["sweep"] += utility[optimum(exercise, sweep(exercise))]
            scores["pack"] += utility[optimum(exercise, PACK)]
            scores["all"] += utility[optimum(exercise, range(64))]
            scores["best_possible"] += max(utility)
            scores["feasible"] += max(utility[j] for j in feasible(exercise))
            scores["incumbent"] += utility[0]
            for sig in r.JURIES:
                test = trials[f"{sig}/6"]
                scores[sig] += utility[test["best"]]
                delta = credit(exercise, utility, test["points"])
                effects[sig] = [u+v for u, v in zip(effects[sig], delta, strict=True)]
        for sig in r.JURIES:
            assert scores["random"]+sum(effects[sig]) == scores[sig]
        rows[name] = dict(scores=dict(scores), credit=effects)
    assert str(rows["application"]["scores"]["random"]) == record["result"]["expected"]
    return rows


if __name__ == "__main__":
    print(Counter(int(a.DIST[list(p)].min(0).sum()) for p in packings()), coefficient())
    d = json.loads((s.e.HERE/"selfplay-5801.json").read_bytes())
    print(json.dumps(analyze(d), default=str))
