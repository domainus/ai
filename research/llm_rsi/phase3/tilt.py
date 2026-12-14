"""Population updates for a finite proof sampler. Ignore zero target mass."""

from dataclasses import dataclass
import itertools

import numpy as np


def antichains(memory):
    """Small instances only. Compare information sets, including the decision itself."""
    if any(any(j < 0 or j >= i for j in p) for i, p in enumerate(memory)):
        raise ValueError("noncausal")
    for flags in itertools.product((False, True), repeat=len(memory)):
        a = tuple(i for i, take in enumerate(flags) if take)
        if all(not (memory[i] | {i}) <= memory[j] for i, j in itertools.combinations(a, 2)):
            yield a


def normalize(z):
    return z - np.logaddexp.reduce(z, axis=-1, keepdims=True)


def indices(paths, memory):
    """Map a successful path to one row per decision and an action index."""
    if paths.ndim != 2 or paths.shape[1] != len(memory) or not len(paths):
        raise ValueError("paths")
    labels = []
    size = 0
    for i, p in enumerate(memory):
        if not p <= set(range(i)):
            raise ValueError("noncausal")
        keys = paths[:, sorted(p)] if p else np.zeros((len(paths), 1))
        _, r = np.unique(keys, axis=0, return_inverse=True)
        labels.append(r.reshape(-1) + size)
        size += r.max()+1
    return np.stack(labels, axis=1)


@dataclass
class Sampler:
    """All probabilities in log space. Target need not have unit mass."""

    action: np.ndarray
    row: np.ndarray
    target: np.ndarray
    q: np.ndarray

    def __post_init__(self):
        if (self.action.shape != self.row.shape or self.row.ndim != 2
                or self.target.shape != (len(self.row),) or self.q.ndim != 2
                or self.q.dtype.kind != "f" or self.row.dtype.kind not in "iu"
                or self.action.dtype.kind not in "iu" or not self.row.size
                or self.row.min() < 0 or self.row.max() >= len(self.q)
                or self.action.min() < 0 or self.action.max() >= self.q.shape[1]
                or not np.allclose(np.logaddexp.reduce(self.q, axis=1), 0, atol=1e-10)):
            raise ValueError("invalid table")
        keep = self.target != -np.inf
        if not keep.any() or not np.isfinite(self.target[keep]).all():
            raise ValueError("invalid target")
        if not keep.all():
            self.row, self.action = self.row[keep], self.action[keep]
            self.target = self.target[keep]
        # A row belongs to a particular decision, even if two contexts look alike.
        position = np.arange(self.row.shape[1])
        self.time = np.full(len(self.q), -1)
        self.time[self.row] = position
        if not (self.time[self.row] == position).all():
            raise ValueError("row shared across decisions")

    def tilt(self):
        z = 2*self.target - self.q[self.row, self.action].sum(1)
        mass = np.logaddexp.reduce(z)
        if not np.isfinite(mass):
            raise ArithmeticError("target outside proposal")
        out = np.full_like(self.q, -np.inf)
        np.logaddexp.at(out, (self.row, self.action), (z - mass)[:, None])
        used = self.time >= 0
        out[used] = normalize(out[used])
        out[~used] = self.q[~used]
        return float(mass), out

    def update(self, alpha):
        mass, r = self.tilt()
        alpha = np.broadcast_to(np.asarray(alpha, dtype=float), (self.row.shape[1],))
        if not (np.isfinite(alpha).all() and (alpha >= 0).all() and (alpha <= 1).all()):
            raise ValueError("mixing weight")
        a = np.r_[alpha, 0.][self.time, None]
        active = (a > 0) & np.isfinite(r)
        # Leave alpha-zero rows intact. Do not take 0 * log(0) on absent actions.
        mix = np.where(a == 0, self.q, -np.inf)
        jump = np.zeros_like(self.q)
        np.subtract(r, self.q, where=active, out=jump)
        np.add(self.q, a*jump, where=active, out=mix)
        self.q = np.where(a == 0, self.q, normalize(mix))
        return mass


def ring(h, odds=1., target_odds=0., recall=0):
    """Two pure words implement all h disjoint additions. Arguments are log odds."""
    if h < 2 or recall < 0:
        raise ValueError("ring size")
    paths = np.tile([[0], [1]], (1, h))
    memory = [set(range(max(0, i-recall), i)) for i in range(h)]
    row = indices(paths, memory)
    q = np.tile(normalize([float(odds), 0.]), (row.max()+1, 1))
    return Sampler(paths, row, normalize([float(target_odds), 0.]), q)


def bad_case(memory, a, rarity):
    """Realize a near-worst tilt on any antichain, with a uniform starting sampler."""
    h = len(memory)
    paths = {tuple([0]*h)}
    for i in a:
        paths.add(tuple(int(j not in memory[i]) for j in range(h)))
    paths = np.array(sorted(paths))
    row = indices(paths, memory)
    logb = np.zeros(len(paths))
    logb[0] = -float(rarity)
    q = np.full((row.max()+1, 2), -np.log(2.))
    return Sampler(paths, row, normalize(.5*logb), q)
