"""Learning a reusable operator from endorsed whole assignments on fresh markets."""
from dataclasses import dataclass

import numpy as np

from . import catalogue as ca
from . import crew
from .crew_screen import split
from .domain import seed


@dataclass
class Sheet:
    matrix: np.ndarray
    f: np.ndarray
    z: np.ndarray
    b: int
    m: int
    key: int

    @classmethod
    def new(cls, key, spec, b, r, m):
        a, reference = ca.supply(key, b, r, m, *spec)
        f = ca.features(a)
        return cls(a, f, split(a, f), b, m, key), reference

    def solve(self, h, starts=1, turns=4, factor=2):
        keys = [seed(self.key, "attempt", j) for j in range(starts)]
        return crew.attempt(self.matrix, keys, turns, (factor-1)*self.b, h)


@dataclass
class Market:
    g: np.ndarray
    residual: np.ndarray
    solved: int
    seen: int

    @classmethod
    def study(cls, key, spec, lessons=4):
        gs, zs = [], []
        for k in range(lessons):
            s, _ = Sheet.new(seed(key, "small", k), spec, 10, 4, 8)
            w, info = s.solve(None)
            if info[0, 0]:
                gs.append(s.f[w[0]].mean(0))
                zs.append(s.z[w[0]].mean(0))
        if not gs:
            return cls(np.zeros(17), np.zeros(17), 0, lessons)
        return cls(np.mean(gs, 0), np.mean(zs, 0), len(gs), lessons)

    def context(self, residual):
        return np.r_[1., self.residual if residual else self.g]


def sufficient(s, witness, residual=True):
    """One normalized least-squares target and design per solved sheet."""
    f = s.z if residual else s.f
    return f.T@f/len(f), f[witness].mean(axis=0)


def fit_weight(samples, ridge=.1):
    """Each sample carries a context, a worker feature Gram matrix, and a mean."""
    context, gram, target = map(np.stack, zip(*samples, strict=True))
    # w[i,j] is the coefficient of context coordinate i times worker feature j.
    n, p = context.shape
    q = target.shape[1]
    square = (context[:, :, None]*context[:, None, :]).reshape(n, p*p)
    tensor = (square.T@gram.reshape(n, q*q)).reshape(p,p,q,q)
    h = tensor.transpose(0,2,1,3).reshape(p*q, p*q)
    h.flat[::p*q+1] += n*ridge
    return np.linalg.solve(h, (context.T@target).ravel()).reshape(p, q)


def specs(root, n):
    """Independent markets. Vary regional specialization and exchange at fixed size."""
    rng = np.random.default_rng(root)
    return [(float(rng.uniform(.5, 1)), 2, float(rng.random()), bool(rng.integers(2)))
            for _ in range(n)]
