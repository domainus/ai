"""The same program can choose edits to a solver or choose edits to itself."""

from fractions import Fraction
from math import comb
from random import Random

import numpy as np

from . import autosearch as a
from .domain import seed
from .landscape import merit

GENERATIONS, PROJECTS, LESSONS = 6, 6, 48
ARMS = ("flat", "static", "first", "self")
JURIES = {"strong": 18, "noisy": 6}


def parameters(key, trace, index):
    """A mosaic with a different source pair on every axis."""
    from .landscape import endpoints
    from .recount_experience import decode

    parent, donor = endpoints(key, trace, index)
    pool = decode(trace)
    order = Random(seed("mosaic", key)).sample(range(len(pool)), len(pool))
    new = list(donor)
    for i, j in enumerate(order):
        for offset in range(len(pool)):
            offer = pool[(j+offset) % len(pool)]
            if (offer[i], offer[i+6]) != (parent[i], parent[i+6]):
                new[i], new[i+6] = offer[i], offer[i+6]
                break
        else:
            raise ValueError("no distinct code")
    return parent, tuple(new)


class Projects:
    """Only the scalar callback crosses into search. Records are public."""
    def __init__(self, key, role, data):
        raw = np.asarray(data)
        if raw.ndim != 3 or raw.shape[1:] not in ((64, 18), (64, 36)):
            raise ValueError("project table")
        self.scores = merit(raw[..., :18])
        self.jury = raw[..., 18:] == 0
        self.order = [a.orders((key, role, i)) for i in range(len(raw))]
        self.cached = {}

    def choose(self, rule, n=None):
        n = len(self.order) if n is None else n
        if not 1 <= n <= len(self.order):
            raise ValueError("project count")
        known = self.cached.setdefault(tuple(rule), [])
        for i in range(len(known), n):
            known.append(a.search(rule, self.order[i], self.scores[i].__getitem__)["best"])
        return known[:n]

    def grade(self, rule, n, jury):
        if not 1 <= jury <= self.jury.shape[2]:
            raise ValueError("jury")
        return int(self.jury[np.arange(n), self.choose(rule, n), :jury].sum())


def programs(key):
    rng = Random(seed("full", key))
    return [tuple(rng.choice(a.OPS) for _ in range(a.BITS)) for _ in range(a.BITS)]


def live(key, tasks, jury, arm):
    if arm not in ARMS:
        raise ValueError("procedure")
    current, first = a.FLAT, None
    path = []
    for g in range(1, GENERATIONS+1):
        build = (key, "live", g)
        donor = a.alternatives(build, current)

        def grade(rule):
            return tasks.grade(rule, g*PROJECTS, jury)

        if arm == "flat":
            options = [current]+programs(build)
            values = [grade(p) for p in options]
            record = dict(points=list(range(len(values))), values=values, best=values.index(max(values)))
            winner = options[record["best"]]
            controller = None
        else:
            controller = {"static": a.FLAT, "first": first or current, "self": current}[arm]
            record = a.search(controller, a.orders(build),
                              lambda vertex: grade(a.combine(current, donor, vertex)))
            winner = a.combine(current, donor, record["best"])
        if first is None and winner != current:
            first = winner
        path.append(dict(controller=controller, update=record, rule=winner))
        current = winner
    return path


def paths(key, tasks):
    return {name: {arm: live(key, tasks, jury, arm) for arm in ARMS}
            for name, jury in JURIES.items()}


def snapshots(path):
    return [a.FLAT]+[tuple(v["rule"]) for v in path]


def teachers(histories):
    return {f"{signal}/{g}": rule for signal, paths_ in histories.items()
            for g, rule in enumerate(snapshots(paths_["self"]))}


def direct(histories, tasks):
    return {signal: {arm: [tasks.choose(r) for r in snapshots(path)]
                     for arm, path in arms.items()} for signal, arms in histories.items()}


def teach(key, histories, exercises, transfer):
    """Train each student on the same six projects, before any shifted outcome."""
    logs, students = [], []
    for i in range(LESSONS):
        job = (key, "teach", i)
        donor = a.alternatives(job, a.FLAT)
        options = [a.combine(a.FLAT, donor, j) for j in range(a.COUNT)]
        tie = a.orders(job)
        trials = {}
        for name, teacher in teachers(histories).items():
            trials[name] = a.search(teacher, tie, lambda j: exercises.grade(options[j], PROJECTS, 18))
        # The following arrays are read only by the analyst, never by any teacher.
        values = [exercises.grade(rule, PROJECTS, 18) for rule in options]
        students.append([transfer.choose(rule) for rule in options])
        logs.append(dict(donor=donor, trials=trials, exercise=values))
    return logs, students


def random_mean(value, utility, m=a.BITS):
    """Expected external utility of a uniform first-best search without replacement."""
    if len(value) != len(utility) or not 0 <= m < len(value):
        raise ValueError("length or budget")
    count = comb(len(value)-1, m)
    worse = sum(int(v <= value[0]) for v in value[1:])
    numerator = Fraction(comb(worse, m)*int(utility[0]))
    for v in sorted(set(value[1:])):
        if v > value[0]:
            indices = [j for j in range(1, len(value)) if value[j] == v]
            ways = comb(worse+len(indices), m)-comb(worse, m)
            numerator += Fraction(ways*sum(int(utility[j]) for j in indices), len(indices))
            worse += len(indices)
    return numerator/count
