"""Conditional lower bound by separating the two outer parts of the gap."""

from itertools import combinations, product

import numpy as np

from . import and_census, and_word as w, tower as t

OPS = t.MOVES
INDEX = {p: i for i, p in enumerate(OPS)}
STEP = np.array([[INDEX[w.rename(g, p)] for p in OPS] for g in OPS])
COMM = np.array([[t.commutes(g, p) for p in OPS] for g in OPS])
POINTS = list(combinations(range(6), 2))
LINES = [p for p in combinations(POINTS, 3) if len(set(sum(p, ()))) == 6]


def point(g):
    return tuple(i for i, j in enumerate(g) if i == j)


def line(g):
    return tuple(sorted([*w.pairs(g), point(g)]))


def rename(g, x):
    return tuple(sorted((g[x[0]], g[x[1]])))


def singles(good, step, root):
    allowed = list(map(int, np.flatnonzero(good[step[:, root]])))
    two = [((0, u), (1, v)) for u, v in product(allowed, repeat=2) if good[step[u, step[v, root]]]]
    if any(good[step[a, step[b, step[c, root]]]] for (_, a), (_, b) in two for c in allowed
           if good[step[a, step[c, root]]] and good[step[b, step[c, root]]]):
        raise ArithmeticError("three singletons")
    return two


def saturate(good, step, root):
    level = singles(good, step, root)
    counts = [len(level)]
    choices = np.where(good[step[:, step[:, root]]])
    for i in range(2, 6):
        level = [z for prev in level for z in and_census.extend(prev, i, good, step, root, choices)]
        counts.append(len(level))
    if any(next(and_census.extend(z, 6, good, step, root, choices), None) for z in level):
        raise ArithmeticError("fifth double")
    return counts+[0], level


def relaxed():
    """Send a pair into a matching, or dually a matching through a pair."""
    d, p = ((0, 1), (2, 3), (4, 5)), (0, 2)
    pairs = np.array([[POINTS.index(rename(g, q)) for q in POINTS] for g in OPS])
    dual = np.array([[LINES.index(tuple(sorted(rename(g, q) for q in l))) for l in LINES]
                     for g in OPS])
    return [saturate(np.array([q in d for q in POINTS]), pairs, POINTS.index(p))[0],
            saturate(np.array([p in l for l in LINES]), dual, LINES.index(d))[0]]


def images(half, anchor, count):
    """All ways to insert count unconditional letters among the first two old letters."""
    for slots in combinations(range(count+2), count):
        z = np.full((1, 8), INDEX[anchor])
        old = iter(zip((0, 1, 2, 1, 0), half))
        for j in range(5+count):
            if j in slots:
                z = STEP[:, z].reshape(-1, 8)
            else:
                bit, g = next(old)
                z = np.where(np.arange(8) >> bit & 1, STEP[g, z], z)
        yield z


def neighborhoods(halves, anchor):
    dist = [0, 0, 0]
    for half in halves:
        start, = images(half, anchor, 0)
        neighbors = COMM[start[0]].all(0)
        if neighbors.sum() != 3:
            raise ArithmeticError("common neighborhood")
        for num in (1, 2):
            for z in images(half, anchor, num):
                kept = COMM[z].all(1)
                if kept[:, ~neighbors].any():
                    raise ArithmeticError("new common neighbor")
                for size in kept.sum(1):
                    if size:
                        dist[int(size)-1] += 1
    return dist


def separate():
    counts, seeds = saturate(COMM[INDEX[t.A]], STEP, INDEX[t.B])
    if len(seeds) != 256 or any(tuple(f for f, _ in z) != (2, 3, 0, 3, 2, 4, 5, 1, 5, 4) for z in seeds):
        raise ArithmeticError("saturated shape")
    letters = [tuple(g for _, g in z) for z in seeds]
    halves = {z[:5] for z in letters}, {z[5:][::-1] for z in letters}
    for r, s in {(OPS[z[2]], OPS[z[7]]) for z in letters}:
        if (point(t.B) != point(w.rename(s, t.B)) or line(t.A) != line(w.rename(r, t.A))
                or point(t.A) in line(r) or point(t.B) in line(r)
                or point(s) in line(t.B) or point(s) in line(t.A)):
            raise ArithmeticError("endpoint incidence")
    return dict(counts=counts, halves=[len(s) for s in halves],
                kept=[neighborhoods(side, anchor) for side, anchor in zip(halves, (t.A, t.B))])
