"""Public transfer between profile systems. No hidden matrices in a policy input."""
from dataclasses import dataclass

import numpy as np

from . import dialects
from .domain import seed


def partial(matrix, power=0., tol=1e-9):
    """Transform identified singular directions only."""
    left, s, right = np.linalg.svd(matrix, full_matrices=False)
    keep = s > tol
    return (left[:,keep]*s[keep]**power)@right[keep]


@dataclass
class Exercise:
    old: dialects.Table
    new: dialects.Table
    source: np.ndarray
    cost: np.ndarray
    key: int

    @property
    def d(self):
        return len(self.source)

    def vector(self, signal=2.):
        return self.source/(self.d/signal**2+self.old.rho)

    def add(self, response, signal=2.):
        return np.outer(response, self.source)/(self.d/signal**2+self.old.rho+self.new.rho)


def draw(t, rotation, params, signal=2., source=(12,4,6)):
    q = signal*dialects.direction(seed(t,"market"),len(rotation))
    old, p = dialects.example(seed(t,"a"),q,*source)
    new, u = dialects.example(seed(t,"b"),rotation@q,*params)
    y, cost = old.solve(seed(t,"fit"))
    src = old.summary(y[0]) if cost[0,0] else np.zeros(len(rotation))
    return Exercise(old,new,src,cost[0],seed(t,"target")), (p,u,q)


def norm_field(t):
    return (np.square(t.z).sum(1)-t.z.shape[1])/(.5*t.z.shape[1])**.5


def record(e, field):
    """Return the exact witness statistic or an untrusted trajectory summary on a miss."""
    y, meta, log = e.new.search(e.key,field,record=True)
    work = meta[0]
    value = (e.new.summary(y[0]) if work[0]
             else e.new.b*e.new.z[log[:,1]].mean(0))
    return value, work
