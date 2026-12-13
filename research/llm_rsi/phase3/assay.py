"""Public embedding search. One scoring language for search plans and for their selectors."""
from dataclasses import dataclass
from random import Random

import numpy as np

from . import irreducible as ir, obstruction as o, typed
from .domain import seed

RUNGS = (5, 7, 9, 11, 13, 16)
PROBES = (("P", 3, 4), ("P", 3, 7), ("N", 2, 6),
          ("N", 3, 6), ("H", 2, 6), ("H", 3, 6))
CAP = 120
LIMIT = 96
WIDTH = 16
CASES = "PNHA"
FEATURES = "WCRDFE"
START = ("+3PC",)
ALL = ("+3AC",)


def singleton_edges(graph, rows):
    """A different mask partition on every other incident edge, at both endpoints."""
    def signature(row):
        ids = {}
        return tuple(ids.setdefault(int(value), len(ids)) for value in row)

    unique = set()
    for i, js in enumerate(o.neighbors(graph)):
        keys = [signature(rows[i, j]) for j in js]
        unique.update((i, j) for j, k in zip(js, keys) if keys.count(k) == 1)
    return {(i, j) for i, j in graph if (i, j) in unique and (j, i) in unique}


def orders(graph, hot, key):
    """Four connected orderings, two independent tie draws and two dynamic priorities."""
    adj = list(map(set, o.neighbors(graph)))
    solo = [set() for _ in adj]
    for i, j in hot:
        solo[i].add(j)
        solo[j].add(i)
    out, expected = [], []
    for t in range(8):
        rng = Random(seed("priority", key, t))
        group = list(range(len(adj)))
        seen, plan = set(), []
        visited, rank = 0, 0
        while len(plan) < len(adj):
            def groups(i):
                return {group[k] for k in (adj[i]-solo[i]) & seen}

            def gain(i):
                return len(groups(i))+len(solo[i] & seen)

            def score(i):
                c, d = len(adj[i] & seen), len(adj[i])
                future = adj[i]-seen
                bridges = sum(bool(adj[k] & seen) for k in future)
                return ((c, d), (c, bridges, d), (gain(i), len(solo[i]), d),
                        (gain(i), bridges, c, d))[t % 4]+(rng.random(),)

            i = max((j for j, a in enumerate(adj) if j not in seen and
                     (not seen or a & seen)), key=score)
            rank += gain(i)
            visited += 36**(len(plan)+1)*9**(len(graph)-rank)
            merge = groups(i)
            for j in seen:
                if group[j] in merge:
                    group[j] = i
            plan.append(i)
            seen.add(i)
        out.extend([plan, plan])
        expected.extend([visited, visited])
    return np.array(out, dtype=np.int32), [7, 5]*8, expected.index(min(expected))


def features(hits, traces):
    """Every entry uses only observable execution. Higher is always more."""
    fuel = traces.sum(1)
    rank = np.sign(fuel[None, :]-fuel[:, None]).sum(axis=1)
    depth = (traces > 0).sum(1)
    n = traces.shape[1]
    return np.stack([100*hits, (LIMIT-fuel)*100//LIMIT,
                     rank*100//len(fuel), depth*100//n,
                     100*traces[:, n//2:].sum(1)//fuel, 100*((hits == 0) & (fuel < LIMIT))], axis=1)


def encode(terms):
    weights = np.zeros((3, len(FEATURES)), dtype=np.int64)
    for term in terms:
        if (len(term) != 4 or term[0] not in "+-" or term[1] not in "123456789"
                or term[2] not in CASES or term[3] not in FEATURES):
            raise ValueError("score instruction")
        c, f = CASES.index(term[2]), FEATURES.index(term[3])
        if c == 3:
            weights[:, f] += int(term[:2])
        else:
            weights[c, f] += 3*int(term[:2])
    return weights.ravel()


def balance(x):
    """Two probes in each channel. Shape [plan,18]."""
    if len(x) != 6:
        raise ValueError("expected two P, two N, two H")
    return np.concatenate([a+b for a, b in zip(x[::2], x[1::2], strict=True)], axis=1)


def choose(records, judges):
    return np.argmax(records @ np.stack([encode(rule) for rule in judges]).T, axis=-2)


@dataclass
class School:
    key: int
    graph: tuple
    special: set
    plans: np.ndarray
    modes: list
    prior: int

    def probe(self, role):
        out = []
        for j, (style, d, q) in enumerate(PROBES):
            world = typed.host(self.graph, self.special, seed(self.key, role, j), q*d, d, style)
            hits, traces, _ = world.apply(self.plans, LIMIT, self.modes)
            out.append(features(hits, traces))
        return balance(out)

    def exam(self, role, rungs, repeats, extra=0):
        """Repetitions randomize search order within each type, leaving the task fixed."""
        costs = []
        for rung in rungs:
            world = typed.host(self.graph, self.special, seed(self.key, role, rung), 4*rung, 4)
            for trial in range(repeats):
                copy = world.shuffle(seed(self.key, role, rung, trial))
                hits, traces, _ = copy.apply(self.plans, CAP+extra, self.modes)
                costs.append(np.where(hits, traces.sum(1), CAP+extra+1))
        return np.array(costs).reshape(len(rungs), repeats, WIDTH)


def build(key, shift=False):
    graph = ir.assemble(seed("pattern", key), [23 if shift else 21])
    special = set(Random(key).sample(graph, round(len(graph)*.225)))
    sample = typed.host(graph, special, seed("observe", key), 12, 2)
    menu = orders(graph, singleton_edges(graph, sample.rows), key)
    return School(key, graph, special, *menu)
