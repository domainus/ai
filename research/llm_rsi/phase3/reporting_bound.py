"""First-request information boundary for the public SQL testing model."""

from fractions import Fraction as Q
from math import prod

import numpy as np

from . import reporting as r


def possible(doc):
    cols,vals = zip(*doc,strict=True)
    pool = np.flatnonzero((r.TABLE[:,cols]==vals).all(1))
    masks = []
    for j in range(len(r.MEASURES)):
        if j in cols:
            continue
        for value in np.unique(r.TABLE[pool,j]):
            matches = (r.TABLE[pool,j]==value)
            if value!=-99 and 15*len(pool)<=100*matches.sum()<=60*len(pool):
                masks.append(matches)
    if not masks:
        raise ValueError("infeasible contract")
    return pool,np.array(masks,dtype=bool)


def strength(doc):
    pool,mask = possible(doc)
    multiplicity = mask.sum(1)
    mass = multiplicity@mask
    return [r.UNIVERSE[i] for i in pool],mass,int(multiplicity.sum())


def first(doc):
    words,mass,n = strength(doc)
    return words[int(mass.argmax())],Q(int(mass.max()),n),Q(int(mass.sum()),n*len(words))


def upper(docs,attempts):
    if type(attempts) is not int or attempts<0:
        raise ValueError("attempts")
    return min(Q(1),attempts*prod(first(doc)[1] for doc in docs))


def representative(doc,raw):
    """Nearest permitted multiset by replacing individual readings or padding."""
    pool, _ = possible(doc)
    a = np.array([x.count(t) for x in raw for t in r.CODES]).reshape(len(raw),-1)
    b = np.array([r.UNIVERSE[i].ljust(6,"X").count(t) for i in pool for t in r.CODES]).reshape(len(pool),-1)
    return pool[abs(a[:,None]-b).sum(2).argmin(1)]


def greedy(doc,k):
    """Fixed maximum-coverage writer. Ties use universe order."""
    pool,mask = possible(doc)
    weight = mask.sum(1)
    result = []
    for _ in range(k):
        choice = int((weight@mask).argmax())
        result.append(r.UNIVERSE[pool[choice]])
        weight[mask[:,choice]] = 0
    return result
