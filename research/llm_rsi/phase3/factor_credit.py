"""Reweight evidence only. No pair identity, context or degree enters the recipe."""

import numpy as np

from . import factor_search as s, factors as f
from .domain import seed

RULES = ("reward","early","late","reject","shared","first","best","novel",
         "confident","uncertain","prefix","unique")
BASIS = dict(zip(RULES,np.eye(len(RULES)),strict=True))


def signals(batch):
    """Recipe by choice, with the same shortest-sibling tie order as 46B."""
    size = batch.sizes
    if len(size)<2 or batch.steps is None:
        raise ValueError("need at least two detailed paths")
    b = size.argmin()
    gap = (size-size[b])[:,None]
    n = int(size.max())
    path = batch.words[:,:n]
    prob = batch.steps[:,:n,-1]
    tag = np.zeros(int(path.max())+2,bool)
    tag[path[b,:size[b]]] = True
    free = prob>0
    disagree = ~tag[path] & free
    rejected = disagree & (gap>0)
    early = rejected & (disagree.cumsum(1)<=gap)
    late = rejected & (disagree[:,::-1].cumsum(1)[:,::-1]<=gap)
    first = (free.cumsum(1)<=gap) & free
    win = free & (gap==0) & (gap.max()>0)
    lose = free & (gap>0)
    repeated = np.bincount(path[path>=0],minlength=len(tag))
    k = len(size)
    reward = (size-size.mean())[:,None]*free*(k/(k-1))
    return np.stack((reward,early,late,rejected,lose&~disagree,first,
                     win*(-1.),win*(repeated[path]<k)*(-1.),
                     rejected*prob,lose*(1-prob),lose*(np.arange(n)<size[:,None]/2),
                     lose*(repeated[path]==1)),axis=0)/k


def recipes(batch, control=None):
    w = signals(batch)
    n = w.shape[-1]
    scores = batch.steps[:,:n,:s.DIM].reshape(-1,s.DIM)
    if control is None:
        return w.reshape(len(RULES),-1) @ scores
    # Additional fixed controls are unavailable to the learned mixer.
    k = len(batch.sizes)
    path = batch.words[:,:n]
    free = batch.steps[:,:n,-1]>0
    if control=="null":
        # First trial is an exchangeable sibling. Ignore costs completely.
        delta = (free & ~np.isin(path,path[0]))/k
    elif control=="duel":
        b = batch.sizes.argmin()
        delta = w[RULES.index("reject")].copy()
        for j in np.flatnonzero(batch.sizes>batch.sizes[b]):
            delta[b] -= (free[b] & ~np.isin(path[b],path[j]))/k
    else:
        raise ValueError("unknown control")
    return (delta.reshape(1,-1) @ scores)


def collect(table,key,size,count=8,widths=(10,11,12,13,14),density=1.2,control=None):
    rng = np.random.default_rng(seed("width",key))
    out = np.empty((size,len(RULES) if control is None else 1,s.DIM))
    work = np.zeros(4,dtype=np.int64)
    for i,n in enumerate(rng.choice(widths,size)):
        job = f.sample(int(n),density,[key,i])
        batch = s.run(job,table,count,[key,i],detail=True)
        batch.replay(job)
        out[i] = recipes(batch,control)
        work += batch.sizes.sum(),int(batch.info[:,0].sum()),int(batch.info[:,1].sum()),int(np.ptp(batch.sizes)>0)
    return out, dict(zip(("size","steps","candidates","varied"),work.tolist(),strict=True))
