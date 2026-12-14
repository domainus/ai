"""Ask for one other proof per eligible problem. Teach only the certified moves."""

from dataclasses import dataclass

import numpy as np

from . import deletion as d, fence, suffix as p, xor as x
from .domain import seed


@dataclass
class Room:
    # Inputs visible before selecting a challenge. id is the problem index.
    features: np.ndarray
    id: np.ndarray
    cues: np.ndarray
    exposed: np.ndarray
    eligible: np.ndarray
    # Evaluation table indexed only after challenge selection.
    gains: np.ndarray
    cost: np.ndarray
    yields: np.ndarray
    missing: np.ndarray
    feasible: np.ndarray

    def harvest(self, which):
        if not np.array_equal(self.id[which], np.arange(len(self.eligible))):
            raise ValueError("expected one question per active problem")
        teach = self.exposed.copy()
        dest = self.yields[which].ravel()
        teach[dest[dest >= 0]] = True
        if teach.sum()-self.exposed.sum() != self.gains[which].sum():
            raise ArithmeticError("different coverage")
        return self.cues, teach

    def log(self, which):
        return dict(tasks=len(which), offered=len(self.id), total=len(self.cues),
                    possible=int(self.feasible.sum()), known=int(self.exposed.sum()),
                    recoverable=int(self.gains[self.select(self.gains)].sum()),
                    chosen=int(self.gains[which].sum()), work=int(self.cost[which].sum()),
                    valid=int((self.gains[which]>0).sum()))

    def select(self, score):
        if score.shape != self.id.shape or not np.isfinite(score).all():
            raise ValueError("scores")
        peak = np.maximum.reduceat(score, self.eligible)
        where = np.flatnonzero(score == peak[self.id])
        return where[np.r_[True, np.diff(self.id[where]) != 0]]


def challenge(rows, h, i, j, key):
    """One fixed continuation search per possible question. No answer from timeouts."""
    child = rows[i]
    x.step(child, j)
    rng = np.random.default_rng(seed(key, "rescue", h))
    keys = rng.bit_generator.random_raw(len(i))
    fix = np.zeros((len(i), 4*rows.shape[1]), bool)
    nodes = np.zeros(len(i), int)
    need = np.arange(len(i))
    for cap in (16384, 1_000_000, 10_000_000):
        if not len(need):
            break
        res = fence.prove(child[need], h-1, cap, keys=keys[need], w=p.demo(),
                          cache=min(cap, 2**18))
        nodes[need] += res.visits
        ok = res.status > 0
        if ok.any():
            ix = need[ok]
            path = np.column_stack((j[ix], res.paths[ok]))
            p.verify(rows[i[ix]], p.Trials(np.ones(len(ix), bool), path, 0, 0))
            fix[ix] = d.frontier(rows.shape[1], path) >= 0
            if not fix[ix, j[ix]].all():
                raise ArithmeticError("missing query")
        need = need[res.status == 0]
    if len(need):
        raise ArithmeticError("unresolved branch")
    return fix, nodes


def room(key, n, h, b):
    a, path = x.tight(key, n, h, b, True)
    p.verify(a, p.Trials(np.ones(b, bool), path, 0, 0))
    _, status, f = x.inspect(a, True)
    legal = status == 1
    known = d.frontier(n, path) >= 0
    i, j = np.nonzero(legal & ~known)
    _, eligible, ids = np.unique(i, return_index=True, return_inverse=True)
    z = f[i,j]
    context = np.add.reduceat(z, eligible) / np.diff(np.r_[eligible,len(i)])[:,None]
    bank = p.bank()
    # Competition is relative to unresolved options on this same task.
    view = np.column_stack((p.cues(z, bank), p.cues(z-context[ids], bank)))
    recovered, work = challenge(a, h, i, j, key)
    if (known & ~legal).any() or (recovered & ~legal[i]).any():
        raise ArithmeticError("not a drop")
    add = recovered & ~known[i]
    names = np.full(legal.shape, -1)
    names[legal] = np.arange(legal.sum())
    credit = np.where(add, names[i], -1)
    feasible = known.copy()
    feasible[i,j] = add[np.arange(len(i)),j]
    if (add & ~feasible[i]).any():
        raise ArithmeticError("conflicting proofs")
    return Room(view, ids, f[legal], known[legal], eligible, add.sum(1), work, credit,
                names[i,j], feasible[legal])
