"""Rebuild a ranking from compatibility tests alone. One program is one update."""
from dataclasses import dataclass

import numpy as np

from .clinic import unit


def soft(scores):
    values = np.exp(scores-scores.max(-1,keepdims=True))
    return values/values.sum(-1,keepdims=True)


@dataclass(frozen=True)
class Readout:
    focus: float
    evidence: float
    prior: float
    subtract: float
    retain: float


class Calibration:
    def __init__(self, boards):
        self.n, self.count, self.sites, self.options, dim = boards.fields.shape
        self.x = boards.fields.reshape(self.n,-1,dim)
        self.a = boards.links.astype(np.float32)

    def blank(self):
        return np.zeros((self.n,self.x.shape[-1]), np.float32)

    def score(self, w):
        return (self.x@w[:,:,None]).reshape(self.n,self.count,self.sites,self.options)

    def probe(self, q):
        a = (self.a@q.reshape(self.n,self.count,-1,1)).reshape(q.shape)
        a -= a.mean(-1,keepdims=True)
        return a/a.std((-1,-2),keepdims=True).clip(min=1e-6)

    def step(self, w, rule):
        scores = self.score(w)
        q = soft(rule.focus*scores)
        votes = self.probe(q)
        target = soft(rule.evidence*votes+rule.prior*scores)
        errors = target - (rule.subtract*q+(1-rule.subtract)/self.options)
        update = (errors.reshape(self.n,1,-1)@self.x)[:,0,:]
        return unit(update+rule.retain*w*(self.count*self.sites))

    def apply(self, rules):
        w = self.blank()
        for rule in rules:
            w = self.step(w,rule)
        return w


UNIFORM = Readout(0,1,0,0,0)
SOFT = Readout(.75,1,0,0,0)
CORRECT = Readout(1.5,2,2,1,.5)
COOL = tuple(Readout(b,b+1,b,int(b>1),1) for b in (.1,.75,1.5,2.5,4,6))
