"""A six-line learning program trained on solver edits and on edits to this program."""

from random import Random

import numpy as np

from . import abstraction as a, assembly as h, experience as e
from .landscape import merit

SIZES = range(1, 7)
MIXED = (1, 2, 4, 8, 16, 31)
JURIES = {"strong": 18, "noisy": 6}
ARMS = ("self", "static", "first", "flat")
STUDENTS = 48


def material(key, role, i):
    return e.seed("abstract", key, role, i)


def offers(key, parent, flat=False, exclude=()):
    """Six candidates at each replacement count. No two identical multisets."""
    rng = Random(e.seed(key, "offer"))
    seen = set() if flat else {parent}
    seen.update(exclude)
    batch = []
    for n in SIZES:
        for _ in SIZES:
            for _ in range(1000):
                new = list(parent)
                for j in rng.sample(range(6), 6 if flat else n):
                    if flat:
                        new[j] = rng.randrange(1, a.MASKS)
                    else:
                        new[j] = rng.choice([k for k in range(1, a.MASKS) if k != new[j]])
                rule = tuple(sorted(new))
                if rule not in seen:
                    break
            else:
                raise ArithmeticError("exhausted draw budget")
            seen.add(rule)
            batch.append(rule)
    return batch


def train(teacher, history, options):
    if not history:
        return np.zeros(len(options), dtype=np.int64)
    old = [[a.symbolic(code) for code in row["proposals"]] for row in history]
    scores = [row["reward"] for row in history]
    return a.predict(teacher, a.views(old, scores, [a.symbolic(u) for u in options], teacher))


class Exercises:
    """Leave one menu out within each six-menu episode. The query has no label input."""
    def __init__(self, key, role, batch):
        raw = np.asarray(batch["errors"])
        n = len(raw)
        if n % 6 or raw.shape not in ((n, 36, 18), (n, 36, 36)):
            raise ValueError("menu batch")
        self.jury = raw[:, :, 18:] == 0
        self.ranks = merit(raw[:, :, :18])
        self.key = [material(key, role, i) for i in range(n)]
        self.code = [h.options(k, h.decode(trace)) for k, trace in zip(self.key, batch["traces"], strict=True)]
        self.sources = np.asarray([[a.source(p) for p in menu] for menu in self.code])
        self.tie = np.array([np.random.default_rng(e.seed(k, "tie")).permutation(36) for k in self.key])
        self.fits = np.stack([self.fit(i, [j for j in range(i//6*6, i//6*6+6) if j != i])
                              for i in range(n)])
        self.cache = {}

    def fit(self, i, support):
        if i in support:
            raise ValueError("own labels")
        return a.views(self.sources[support], self.ranks[support], self.sources[i, self.tie[i]])

    def deploy(self, rule, n=None):
        # One independent fit per returned menu, with no communication between fits.
        n = len(self.key) if n is None else n
        if not 1 <= n <= len(self.key):
            raise ValueError("menu count")
        rule = tuple(rule)
        ids = self.cache.setdefault(rule, [])
        for i in range(len(ids), n):
            scores = a.predict(rule, self.fits[i])
            ids.append(int(self.tie[i, scores.argmax()]))
        return ids[:n]

    def grade(self, rule, n, jury):
        if not 1 <= jury <= self.jury.shape[2]:
            raise ValueError("jury size")
        return int(self.jury[np.arange(n), self.deploy(rule, n), :jury].sum())


def choose(key, current, teacher, record, flat=False):
    candidates = offers(key, current, flat)
    priority = train(teacher, record, candidates)
    index = 6*np.arange(6)+(priority*int(not flat)).reshape(6, 6).argmax(1)
    return [current]+[candidates[i] for i in index]


def live(key, projects, name, jury):
    if name not in ARMS:
        raise ValueError("unknown controller")
    current, first, history = a.WHOLE, None, []
    for g in SIZES:
        teacher = {"self": current, "first": first or current,
                   "static": a.WHOLE, "flat": a.WHOLE}[name]
        candidates = choose((key, g), current, teacher, history, name == "flat")
        reward = [projects.grade(p, 6*g, jury) for p in candidates]
        winner = reward.index(max(reward))
        current = candidates[winner]
        if winner and first is None:
            first = current
        history.append(dict(teacher=teacher, proposals=candidates, reward=reward,
                            winner=winner, rule=current))
    return history


def discover(key, tasks):
    return {sig: {name: live(key, tasks, name, k) for name in ARMS} for sig, k in JURIES.items()}


def snapshots(path):
    return [a.WHOLE]+[tuple(v["rule"]) for v in path]


def teachers(history):
    return {f"{sig}/{g}": rule for sig, arms in history.items()
            for g, rule in enumerate(snapshots(arms["self"]))}


def pending(key, i, data):
    tried = {tuple(v) for row in data for v in row["proposals"]}
    options = offers((key, "exam", i), a.WHOLE, exclude=tried)
    Random(e.seed(key, "exam order", i)).shuffle(options)
    return options


def teach(key, histories, exercise, application):
    """Only the teaching exercises reveal student performance to a teacher."""
    logs, students = [], []
    for i in range(STUDENTS):
        data = []
        for j in range(6):
            block = offers((key, "teach", i, j), a.WHOLE)[::6]
            data.append(dict(proposals=block, reward=[exercise.grade(x, 6, 18) for x in block]))
        options = pending(key, i, data)
        out = {sig: int(train(rule, data, options).argmax()) for sig, rule in teachers(histories).items()}
        logs.append(dict(train=data, pick=out))
        students.append([application.deploy(rule) for rule in options])
    return logs, students
