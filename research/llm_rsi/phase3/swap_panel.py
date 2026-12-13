"""Public practice. A student observes only queried interchanges and delays."""
from dataclasses import dataclass

import numpy as np

from . import job_exchange as ex
from .dispatch import IDEAL
from .domain import seed

NAMES = ex.CUES+"I"
WIDTH = len(NAMES)


def local(x):
    # Load after the change, two local constraints, then recency.
    return 10*x[:, 1]+x[:, 10]+x[:, 11]+x[:, 4]


@dataclass
class Case:
    x: np.ndarray
    gains: np.ndarray
    delay: int
    restart: int

    @classmethod
    def full(cls, key):
        b = ex.practice(key)
        top = b.best.length
        gains = np.array([top-b.play(j)[0] for j in range(len(b.x))], dtype=np.int32)
        return cls(features(b.x), gains, top-IDEAL, b.play(None)[0]-IDEAL)

    def cost(self, policy):
        return int(self.delay-self.gains[policy(self.x).argmax()]) if len(self.x) else self.restart


def features(x):
    return np.column_stack([x, np.ones(len(x))])


class Batch:
    """Flat candidate table with the same first-max decisions as individual boards."""
    def __init__(self, cases):
        self.cases = cases
        self.active = np.flatnonzero([len(c.x) for c in cases])
        self.default = np.array([c.restart for c in cases])
        self.x = np.vstack([c.x for c in cases])
        self.gain = np.concatenate([c.gains for c in cases])
        self.idx = np.repeat(np.arange(len(cases)), [len(c.x) for c in cases])
        self.start = np.cumsum([0]+[len(cases[i].x) for i in self.active])[:-1]
        self.delay = np.array([c.delay for c in cases])

    def costs(self, scores):
        """One column per solver. An empty move list always buys a fresh dispatch."""
        scores = np.asarray(scores)
        if scores.ndim == 1:
            return self.costs(scores[:, None])[:, 0]
        if len(scores) != len(self.x) or not np.isfinite(scores).all():
            raise ValueError("score table mismatch")
        d = np.tile(self.default[:, None], (1, scores.shape[1]))
        if self.active.size:
            best = np.maximum.reduceat(scores, self.start, axis=0)
            owner = np.repeat(best, np.diff(np.r_[self.start, len(scores)]), axis=0)
            where = np.where(scores == owner, np.arange(len(scores))[:, None], len(scores))
            winner = np.minimum.reduceat(where, self.start, axis=0)
            d[self.active] = self.delay[self.active, None]-self.gain[winner]
        return d


def ridge(x, y, penalty=1.0):
    x = np.asarray(x)
    return np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]), x.T@y)


def options(w, inverse, x, y):
    """Student after each possible single observation. Return row vectors and influence."""
    rows = x@inverse
    directions = rows/(1+(x*rows).sum(1, keepdims=True))
    return w+(y-x@w)[:, None]*directions, directions


def update(w, inverse, x, y):
    row = x@inverse
    shift = row/(1+x@row)
    return w+(y-x@w)*shift, inverse-np.outer(shift, row)


def practice(key, n):
    return [Case.full(seed(key, i)) for i in range(n)]
