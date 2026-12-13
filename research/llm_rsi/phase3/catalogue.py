"""Worker supply varies from independent to a small number of shared specialisms."""
from itertools import combinations
from random import Random

import numpy as np

from .crew import rows_of


def supply(key, b, r, mult, local, width=2, exchange=0., whole=False):
    """Worker rows uniformly shuffled. Keep the known construction for public ceilings only."""
    if not (2 <= width <= b and 2 <= r <= 6 and b*r <= 512 and
            1 <= mult <= 36 and b*mult <= 8192 and 0 <= local <= 1 and 0 <= exchange <= 1):
        raise ValueError("catalogue parameters")
    rng = Random(key)
    groups = np.arange(b*r).reshape(b, r).tolist()
    # Co-occurrence in the ordinary worker catalogue need not match the core crews.
    # Move job types among the core workers, preserving a full feasible cover.
    core = list(range(b*r))
    if exchange:
        if whole:
            moved = [a for g in rng.sample(groups, round(exchange*b)) for a in g]
        else:
            moved = rng.sample(core, round(exchange*b*r))
        for dest, value in zip(moved, rng.sample(moved, len(moved)), strict=True):
            core[dest] = value
    workers = [core[i:i+r] for i in range(0, b*r, r)]
    for _ in range(b*(mult-1)):
        candidates = range(b*r)
        if rng.random() < local:
            candidates = [a for g in rng.sample(groups, width) for a in g]
        workers.append(rng.sample(candidates, r))
    order = rng.sample(range(len(workers)), len(workers))
    x = np.zeros((len(order), b*r), bool)
    x[np.arange(len(order))[:, None], np.array(workers)[order]] = True
    return x[:, rng.sample(range(b*r), b*r)], np.flatnonzero(np.array(order) < b)


def normal(x):
    return (x-x.mean(0))/np.maximum(x.std(0), 1e-6)


def features(x):
    """Candidate data computed without selecting any worker or reading the planting."""
    rows = rows_of(x)
    m, r = rows.shape
    p, q = np.array(list(combinations(range(r), 2))).T
    # Entries C[j,k] count workers qualified for both job types.
    a = x.astype(float)
    c = a.T@a
    deg = c.diagonal()[rows]
    pairs = c[rows[:, p], rows[:, q]]-1
    shared = pairs/np.sqrt(deg[:, p]*deg[:, q])
    # Subtract the other r-2 jobs guaranteed by the candidate.
    d = c.copy()
    np.fill_diagonal(d, 0.)
    d = (d > 0).astype(float)
    common = (d@d.T)[rows[:, p], rows[:, q]]-(r-2)
    cols = [deg.sum(1), np.log(deg).sum(1), deg.min(1), deg.max(1), deg.std(1),
            pairs.sum(1), (pairs > 0).sum(1), pairs.max(1), pairs.min(1),
            pairs.std(1), shared.sum(1), shared.min(1), shared.max(1),
            common.sum(1), common.min(1), common.max(1), common.std(1)]
    return normal(np.stack(cols, axis=1))
