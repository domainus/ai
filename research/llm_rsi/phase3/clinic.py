"""Public diagnostic test design. Only boards, never planted answers, enter a planner."""
from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np

from .domain import seed


@dataclass(frozen=True)
class Boards:
    fields: np.ndarray       # laboratory, board, site, option, descriptor
    links: np.ndarray        # laboratory, board, flattened site-option pair, same

    def __post_init__(self):
        n, l, k, m, _ = self.fields.shape
        if self.links.dtype != bool or self.links.shape != (n, l, k*m, k*m):
            raise ValueError("invalid compatibility matrix")


def unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-8)


def labs(key, count, d):
    """Private only to this public generator. Each lab has its own random convention."""
    rng = np.random.default_rng(seed("clinic", key, "convention"))
    return unit(rng.standard_normal((count,d), dtype=np.float32))


def generate(key, direction, l, k, m, p=.5):
    n, d = direction.shape
    if min(k,m,d) < 2 or not 0 < p < 1:
        raise ValueError("invalid public problem")
    rng = np.random.default_rng(seed("clinic", key, l, k, m))
    x = rng.standard_normal((n,l,k,m,d), dtype=np.float32)
    best = (x.reshape(n,-1,d)@direction[:,:,None]).reshape(n,l,k,m).argmax(-1)
    edges = rng.random((n*l,k*m,k*m), dtype=np.float32) < p
    edges = np.triu(edges, 1)
    edges |= edges.swapaxes(1,2).copy()
    grid = edges.reshape(n*l,k,m,k,m)
    a = np.arange(k)
    index = best.reshape(n*l,k)
    grid[np.arange(n*l)[:,None,None],a[None,:,None],index[:,:,None],
         a[None,None,:],index[:,None,:]] = True
    grid[:,a,:,a,:] = False
    return Boards(x, edges.reshape(n,l,k*m,k*m))


def verify(boards, picks):
    """An independent certificate check including every pair. No convention needed."""
    n, l, k, m, _ = boards.fields.shape
    if (picks.ndim != 4 or picks.shape[:2] != (n,l) or picks.shape[3]!=k or
            picks.dtype.kind not in "iu" or (picks<0).any() or (picks>=m).any()):
        raise ValueError("invalid selection")
    ids = picks.astype(np.int64) + m*np.arange(k)
    src, dst = np.triu_indices(k,1)
    batch = np.arange(n)[:,None,None,None]
    col = np.arange(l)[None,:,None,None]
    return boards.links[batch,col,ids[...,src],ids[...,dst]].all(-1)


def solve(boards, w, key, method="gap", starts=16, noise=.15):
    """Complete one candidate per site in each independent search. Never backtrack."""
    n, l, k, m, d = boards.fields.shape
    if method not in ("gap","product","rank","pairs") or w.shape != (n,d):
        raise ValueError("invalid search")
    rng = np.random.default_rng(seed(key, "solver"))
    s = n*l*starts
    score = (boards.fields.reshape(n,-1,d)@w[:,:,None]).reshape(n*l,k,m)
    index = np.repeat(np.arange(n*l),starts)
    links = boards.links.reshape(n*l,k,m,k,m)
    ix = np.arange(s)
    avail = np.ones((s,k,m),bool)
    picks = np.zeros((s,k),np.int32)
    active = np.ones((s,k),bool)
    ok = np.ones(s,bool)
    scores = score[index]+rng.normal(0,noise,(s,k,m))
    for _ in range(k):
        count = avail.sum(-1)
        toss = rng.random((s,k))
        if method=="gap":
            ordered = np.partition(np.where(avail,scores,-1000.),-2)
            urgency = abs(ordered[:,:,-1]-ordered[:,:,-2]) + 1e-6*toss
        else:
            urgency = -count+toss
        col = np.where(active,urgency,-np.inf).argmax(-1)
        remaining = active.copy()
        remaining[ix,col] = False
        candidates = links[index,col] & avail[:,None,:,:]
        options = candidates.sum(-1)
        valid = avail[ix,col] & ((options>0)|~remaining[:,None,:]).all(-1)
        ok &= valid.any(-1)
        if method=="product":
            order = np.log(options.clip(min=1)).sum(-1)+1e-6*rng.random((s,m))
        elif method=="pairs":
            density = candidates/options.clip(min=1)[...,None]
            block = density.reshape(n*l,starts*m,k*m)
            adj = boards.links.reshape(n*l,k*m,k*m).astype(float)
            order = (block*(block@adj)).sum(-1).reshape(s,m)+1e-6*rng.random((s,m))
        else:
            order = scores[ix,col]
        choice = np.where(valid,order,-np.inf).argmax(-1)
        picks[ix,col] = choice
        active = remaining
        avail = candidates[ix,choice] & active[:,:,None]
    picks = picks.reshape(n,l,starts,k)
    passed = verify(boards, picks)
    if not np.array_equal(passed.ravel(),ok):
        raise ArithmeticError("search and certificate disagree")
    return passed.sum(-1)


@lru_cache(None)
def retries(n, budget):
    return np.array([1-comb(n-x,budget)/comb(n,budget) for x in range(n+1)])


def summarize(rungs, hits, starts=16):
    hits = np.asarray(hits)
    if (len(rungs)!=len(hits) or hits.dtype.kind not in "iu" or
            (hits<0).any() or (hits>starts).any() or starts<16):
        raise ValueError("invalid monitor")
    curves = [retries(starts,b)[hits].reshape(len(rungs),-1).mean(1) for b in (1,4,16)]
    return dict(pooled=[float(y.mean()) for y in curves], rung=np.array(curves).tolist(),
                depth=[max((k for k,p in zip(rungs,y,strict=True) if p>=.5),default=0)
                       for y in curves], hits=int(hits.sum()), total=int(starts*hits.size))
