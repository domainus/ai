"""Paired public proof costs. Keep unpurchased labels inside the experiment."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from random import Random
from time import perf_counter

import numpy as np

from . import cases, foundry, irreducible as ir, obstruction as o, teaching
from .domain import seed
from .pilot import digest

PLACEMENT = (18, 21, 24, 27, 30, 33, 36)
SUPPORT = 24
FUND = 7
FEATURES = "NEDVLTSQHPMC"
PAIRS = np.array(list(combinations(range(4), 2)))


def features(g):
    a = list(map(set, o.neighbors(g)))
    degrees = list(map(len, a))
    tri = sum(len(a[i] & a[j]) for i, j in g)//3
    overlaps = [len(x & y) for x, y in combinations(a, 2)]
    return [len(a), len(g), max(degrees), degrees.count(3), degrees.count(4), tri,
            sum(v >= 2 for v in overlaps), sum(v*(v-1)//2 for v in overlaps)//2,
            sum(v >= 5 for v in degrees), sum(degrees[i]*degrees[j] for i, j in g),
            sum(min(degrees[i], degrees[j]) == 3 for i, j in g), sum(v >= 3 for v in overlaps)]


def trace(spec):
    key, order, shift, repeats, limit = spec
    z = ir.draw(key, order, Random(seed(key, "type")).randrange(8) < (7 if shift else 6))
    g = o.shuffle(z.g, Random(seed(key, "display")))
    task = cases.Problem(g)
    costs, proofs = [], sha256()
    for j in range(repeats):
        path = task.solve(foundry.HAND, teaching.EXPERT, limit, seed(key, "attempt", j))
        if path is not None and cases.verify(g, path, limit) != len(path):
            raise ValueError("invalid proof")
        costs.append(limit+1 if path is None else len(path))
        proofs.update(repr(path).encode())
    if min(costs) < 1:
        raise ArithmeticError("unexpected free task")
    return digest(g), features(g), costs, proofs.hexdigest()


def menus(root, transfer):
    n, reps = (8, 16) if transfer else (6, 4)
    offers = len(PLACEMENT)*4 if transfer else 24
    for c in range(n):
        for j in range(SUPPORT+4*offers):
            key = seed(root, "transfer" if transfer else "development", c, j)
            if transfer and j >= SUPPORT:
                order = PLACEMENT[((j-SUPPORT)//4) % len(PLACEMENT)]
            else:
                order = Random(seed(key, "order")).randint(18, 30)
            yield key, order, transfer, reps, FUND+(3 if transfer and j >= SUPPORT else 0)


@dataclass
class Course:
    x: np.ndarray
    y: np.ndarray
    costs: np.ndarray
    target: np.ndarray
    scale: np.ndarray
    center: np.ndarray

    def query(self, step, pairs, cap):
        if (pairs.shape != (len(self.y), 2) or not np.all((0 <= pairs) & (pairs < 4))
                or not np.all(pairs[:, 0] < pairs[:, 1]) or not 0 <= step < 6
                or cap not in (3, FUND)):
            raise ValueError("bad purchase")
        return np.minimum(self.y[np.arange(len(self.y))[:, None], 4*step+pairs], cap+1)


def prepare(feats, costs):
    x, target = feats[:, :SUPPORT], feats[:, SUPPORT:]
    center, scale = x.mean(axis=1), x.std(axis=1)
    scale[scale == 0] = 1
    norm = (x-center[:, None])/scale[:, None]
    norm *= (np.ptp(x, axis=1)[:, None] != 0)
    problem = (target-center[:, None])/scale[:, None]
    problem *= (np.ptp(x, axis=1)[:, None] != 0)
    def copy(a):
        return np.repeat(a, costs.shape[1], axis=0)
    values = costs.reshape(-1, feats.shape[1])
    return Course(copy(norm), values[:, :SUPPORT], values[:, SUPPORT:].reshape(len(values), -1, 4),
                  copy(problem).reshape(len(values), -1, 4, len(FEATURES)), copy(scale), copy(center))


def build(key, transfer):
    specs = list(menus(key, transfer))
    clock = perf_counter()
    with ProcessPoolExecutor(10, initializer=cases.kernel) as pool:
        tape = list(pool.map(trace, specs, chunksize=4))
    n = 8 if transfer else 6
    features_ = np.array([row[1] for row in tape], dtype=float).reshape(n, -1, len(FEATURES))
    costs = np.array([row[2] for row in tape], dtype=int).reshape(n, features_.shape[1], -1).transpose(0, 2, 1)
    limits = np.array([s[-1] for s in specs]).reshape(n, 1, -1)
    db = prepare(features_, costs)
    sizes = features_[:, SUPPORT:, 0].reshape(-1, len(PLACEMENT) if transfer else 1, 4)
    record = dict(seconds=perf_counter()-clock, digest=digest(tape), rows=len(tape),
                  slots=int(limits.sum()*costs.shape[1]), splits=int(np.minimum(limits, costs).sum()),
                  verified=int((costs <= limits).sum()), timeouts=int((costs > limits).sum()),
                  vertices=sizes.mean(axis=(0, 2)).tolist(), graph_ids=digest([t[0] for t in tape]),
                  # Small public tables allow exact replay of all decisions.
                  features=features_.astype(int).tolist(), costs=costs.tolist())
    return db, record
