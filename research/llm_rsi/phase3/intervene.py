"""A fresh scoring model chooses the first type of a certified embedding search."""
from dataclasses import dataclass

import numpy as np

from . import assay, explain, obstruction as o, typed
from .domain import seed

MODE = 19  # force first, irredundant covers, independent value exclusions
SMALL = 56


def structure(graph, rows):
    """Only masks, adjacency, and type IDs. No planting or generator state."""
    hot = assay.singleton_edges(graph, rows)
    links = list(map(set, o.neighbors(graph)))
    solo = [set() for _ in links]
    for i, j in hot:
        solo[i].add(j)
        solo[j].add(i)

    def features(i):
        v = links[i]
        r = v-solo[i]
        flat = [len(v), len(r), len(solo[i]), int(not solo[i])]
        for group in (r, solo[i]):
            near = [len(links[k]) for k in group]
            tight = [len(solo[k]) for k in group]
            triangles = [len(links[k] & v) for k in group]
            flat.extend([sum(near), max(near, default=0), sum(tight), max(tight, default=0),
                         sum(triangles), sum(len(solo[k] & v) for k in group)])
        return flat

    return np.array([features(i) for i in range(len(links))], dtype=float)


def experience(world, first):
    _, _, _, events = explain.search(world, first[None, :], [7], SMALL)
    return events[0]


@dataclass
class Task:
    school: assay.School
    orders: np.ndarray
    x: np.ndarray

    def test(self, role, rungs, attempts, cap, take=None):
        """As in 13B, 16 starts are independent shuffles of one fixed host."""
        s = self.school
        menu = self.orders if take is None else self.orders[np.asarray(take, dtype=int)]
        result = []
        for q in rungs:
            world = typed.host(s.graph, s.special, seed(s.key, role, q), 4*q, 4)
            for i in range(attempts):
                copy = world.shuffle(seed(s.key, role, q, i))
                win, trace, _, _ = explain.search(copy, menu, [MODE]*len(menu), cap)
                result.append(np.where(win, trace.sum(1), cap+1))
        return np.array(result).reshape(len(rungs), attempts, len(menu))


def build(key, shift=False):
    s = assay.build(key, shift)
    g = s.graph
    n = len(s.plans[0])
    orders = np.array([[u]+[v for v in s.plans[0] if v != u] for u in range(n)])
    hot = typed.host(g, s.special, seed(key, "stress"), 12, 2, "H")
    plain = typed.host(g, s.special, seed(key, "normal"), 21, 3, "P")
    x = np.column_stack([structure(g, hot.rows), experience(hot, s.plans[0]),
                         experience(plain, s.plans[0])])
    return Task(s, orders, x)
