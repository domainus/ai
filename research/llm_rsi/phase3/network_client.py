"""Spend a fixed branch cap on new clients after the public policies have frozen."""
import numpy as np

from . import clinic
from .domain import seed
from .network import SITES, draw, signs, solve

RUNGS = (6,9,14,22,32,48,64)
SIZE = 14
ATTEMPTS = 16
CAP = 64


def ranker(words, seen):
    # Every descriptor has one independent block per target role.
    if seen.dtype!=bool or seen.shape!=words.shape[:-1]:
        raise ValueError("incorrect roles")
    v = signs(words).astype(np.float32)*seen[...,None]
    return clinic.unit(v.reshape(len(words),-1))


def client(key, latent, width):
    n,d = latent.shape
    rng = np.random.default_rng(seed("network-client",key,width))
    x = rng.standard_normal((n,SIZE*width,d),dtype=np.float32)
    preferred = (x@latent[...,None]).reshape(n,SIZE,width).argmax(-1)
    masks = draw(rng,preferred,width,.82*width**(-2/(SIZE-1)))
    noise = rng.standard_normal((n,ATTEMPTS,SIZE,width),dtype=np.float32)
    return masks,x,noise


def solve_client(board, rank, known, budget):
    """Inject exploration proportional to unresolved descriptor blocks."""
    masks,x,noise = board
    n,k,m,_ = masks.shape
    scores = (x@rank[...,None]).reshape(n,1,k,m)
    uncertainty = (1-known.mean(-1))**.5
    scale = (.15+.6*uncertainty)[:,None,None,None].astype(np.float32)
    order = np.argsort(-(scores+scale*noise),axis=-1)
    priority = np.zeros(order.shape[:-1],np.int32)
    picks,work = solve(masks,order,priority,budget)
    return (picks>=0).all(-1).sum(-1),work.sum()


def evaluate(key, words, estimates, rungs=RUNGS, batch=32):
    """Estimate mappings are (words, known mask, cap) and use only probed relations."""
    n,q,d = words.shape
    if d!=SITES:
        raise ValueError("client roles")
    latent = ranker(words,np.ones((n,q),bool))
    records,work,ranks = {},{},{}
    for name,(fitted,seen,cap) in estimates.items():
        if fitted.shape!=words.shape:
            raise ValueError("bad policy output")
        ranks[name] = ranker(fitted,seen)
        records[name] = [[] for _ in rungs]
        work[name] = 0
    for g,width in enumerate(rungs):
        for i in range(0,n,batch):
            sl = slice(i,i+batch)
            task = client((key,i),latent[sl],width)
            for name,(_,seen,cap) in estimates.items():
                hits,cost = solve_client(task,ranks[name][sl],seen[sl],cap)
                records[name][g].extend(hits.tolist())
                work[name] += int(cost)
    return {a:dict(clinic.summarize(rungs,h),counts=h,spent=work[a],cap=estimates[a][2],
                   attempts=ATTEMPTS*n*len(rungs)) for a,h in records.items()}
