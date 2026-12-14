"""Make binary program-writing problems from trials of competing splits."""

from time import perf_counter

import numpy as np

from . import selftree as st
from .domain import seed


def percentiles(cues):
    # Midranks assign .5 to columns that are constant across the actions.
    v=np.rint(cues*1e7)
    a,b=v[:,None],v[None,:]
    return ((a>b)+.5*(a==b)).mean(axis=1)


def evaluate(bank,x):
    k,a,b,c,t=bank.T
    u,v,z=x[...,a],x[...,b],x[...,c]
    lo,hi=np.minimum(u,v),np.maximum(u,v)
    avg=(u+v)/2
    score=np.choose(k,(u,lo,hi,avg,u-v,np.abs(u-v),lo-z,hi-z,avg-z))
    return (score>t/100.+1e-10).astype(np.uint8)


def contrast(job,rng,limit):
    """Sample one checked hit and one miss among forced roots on the same task."""
    roots=np.flatnonzero((job.cols>0)&(job.cols!=job.rows))
    keys=rng.bit_generator.random_raw(len(roots))
    hits=[]
    work=np.zeros(5,np.int64)
    for j,key in zip(roots,keys):
        _,count=job.run([key],"hard_gini2",limit,root=j)
        work+=count[0]
        hits.append(count[0,0]==1)
    work[0]=len(roots)
    if not any(hits) or all(hits):
        return None,work
    i=rng.choice(np.flatnonzero(hits))
    j=rng.choice(np.flatnonzero(~np.array(hits)))
    return percentiles(job.cues()[roots])[[i,j]],work


def scout(key,budget):
    """Unrelated I/O examples. Never pass the planted program to the solver."""
    rng=np.random.default_rng(seed("writing",key))
    samples=[]
    cost=np.zeros(5,np.int64)
    for h in range(budget):
        d=int(rng.integers(3,5))
        n=int(rng.integers(32 if d==3 else 48,65))
        w=int(rng.integers(12,25))
        z,work=contrast(st.example([key,h],n,w,d),rng,2**(d+2))
        cost+=work
        if z is not None:
            samples.append(z)
    return np.stack(samples),cost


def lessons(source,bank,key,n,d,requests):
    rng=np.random.default_rng(seed("meta-tables",key,n,d))
    x=evaluate(bank,source)
    for _ in range(requests):
        batch=rng.choice(len(x),size=n//2,replace=False)
        yield st.Task(x[batch].reshape(n,-1),np.tile([1,0],n//2),d)


def menu(full,key,control=False):
    rng=np.random.default_rng(seed("menu",key))
    basic=full[:32].copy()
    if control:
        other=basic.copy()
        other[:,4]=50
    else:
        other=full[32+rng.choice(128,32,replace=False)]
    return np.concatenate([basic,other])


def school(full,key):
    """Fixed evidence stream. Only the code that searches for the next tree changes."""
    begin=perf_counter()
    roots,cost=scout(key,512)
    rng=np.random.default_rng(seed("force",key))
    tests=menu(full,key)
    pairs=[]
    for n,d,limit,b in ((30,3,3,288),(54,4,8,160)):
        for job in lessons(roots,tests,key,n,d,b):
            z,work=contrast(job,rng,limit)
            cost+=work
            if z is not None:
                pairs.append(z)
    return np.stack(pairs)[rng.permutation(len(pairs))],dict(
        roots=len(roots),pairs=len(pairs),work=cost.tolist(),seconds=perf_counter()-begin)
