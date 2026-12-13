"""Public SQL interventions. Joint design of calibration sets and test panels."""

from functools import lru_cache

import numpy as np

from . import breed_sql as sql, tutor_effect as fx


def group(key,n):
    """Indices of the seven nonconstant columns of the order-eight sign matrix."""
    return np.random.default_rng(key).permutation(np.arange(n)%7+1)


def signs(labels):
    if labels.ndim!=1 or labels.dtype.kind not in "iu" or not ((0<labels)&(labels<=7)).all():
        raise ValueError("invalid column codes")
    return np.bitwise_count(np.arange(8)[:,None]&labels.astype(int))%2


def exchange(x,labels,steps=32):
    """Reduce squared Gram norm. With labels, keep within-group counts fixed."""
    g=x.T@x
    d=g.diagonal()
    cost=int(x[0].sum())
    for _ in range(steps):
        start=(g*g).sum()
        for t,row in enumerate(x):
            a=np.flatnonzero(row)
            b=np.flatnonzero(1-row)
            s=g@row
            # Half the exact change for replacing an occupied i by an empty j.
            delta=((2*s[b]+d[b])[None,:]-(2*s[a]-d[a])[:,None]
                   -2*g[np.ix_(a,b)]+2*cost-1)
            if labels is not None:
                groups=labels[t]
                delta[groups[a,None]!=groups[b]] = 0
            i,j=divmod(delta.argmin(),len(b))
            if delta[i,j]>=0:
                continue
            i,j=a[i],b[j]
            g[i]-=row
            g[:,i]-=row
            g[i,i]+=1
            row[i]=0
            g[j]+=row
            g[:,j]+=row
            g[j,j]+=1
            row[j]=1
        if start==(g*g).sum():
            break
    if not np.array_equal(g,x.T@x):
        raise ArithmeticError("Gram matrix")
    return x


@lru_cache(None)
def template(key,n,b,m,panels):
    """Each row pays for b streams. A locked partition leaves (n-b)/7 per group."""
    if not (0<b<n<=64 and 0<=panels<=m and m>0):
        raise ValueError("dimensions")
    rng=np.random.default_rng(key)
    draws=rng.random((m,n))
    if panels==0:
        x=fx.top(draws,b).astype(int)
        return exchange(x,None).astype(bool),None
    if (n-b)%7:
        raise ValueError("not divisible by seven")
    if panels==1:
        labels=group(key,n)
        x=np.ones((m,n),int)
        for j in range(1,8):
            cols=np.flatnonzero(labels==j)
            keep=np.argsort(draws[:,cols],axis=1)[:,:(n-b)//7]
            x[np.arange(m)[:,None],cols[keep]]=0
        h=np.broadcast_to(labels,x.shape)
        return exchange(x,h).astype(bool),h
    pieces=[template(int(rng.integers(2**63)),n,b,len(idx),1)
            for idx in np.array_split(np.arange(m),panels)]
    x,h=(np.vstack(v) for v in zip(*pieces,strict=True))
    return exchange(x.astype(int),h).astype(bool),h


def permute(rng,batch,n):
    return rng.permuted(np.tile(np.arange(n),(batch,1)),axis=-1)


def design(key,batch,n,b,m,panels,design_key):
    rng=np.random.default_rng(key)
    if panels<0:
        return fx.interventions(key,batch,n,b,m=m),None
    t,h=template(design_key,n,b,m,panels)
    cols=permute(rng,batch,n)
    x=t[:,cols].transpose(1,0,2)
    if h is None:
        return x,None
    return x,h[np.arange(m)[None,:,None],cols[:,None,:]]


def guesses(key,method,s,x,h):
    """Uniform unknown signs absorb the unknown policies. Shape (world,trial,8)."""
    rng=np.random.default_rng(key)
    batch,m,n=x.shape
    if method=="raw":
        return s.fit_errors[:,None]
    if method=="balanced":
        return sql.mask(fx.top(rng.random((batch,n,8)),4).transpose(0,2,1))[:,None]
    if method=="shared":
        h=1+permute(rng,batch,n)[:,None]%7
    if method=="fresh":
        remaining=np.sort(np.where(~x,sql.bits(n),np.uint64(0)),axis=-1)[...,s.cost:]
        h=1+permute(rng,batch*m,n-s.cost).reshape(batch,m,-1)%7
        offset=sql.mask(rng.integers(0,2,(batch,m,1,n),dtype=np.uint8))
    elif method in ("locked","shared"):
        remaining=sql.bits(n)
        offset=sql.mask(rng.integers(0,2,(batch,1,1,n),dtype=np.uint8))
    else:
        raise ValueError("unknown panel")
    row=np.arange(8)[:,None]
    code=np.bitwise_count(h[...,None,:]&row)%2
    return (remaining[...,None,:]*code).sum(-1)^offset


def reward(x,reports,errors):
    """One score per row. All policies use the same eight guesses within each report set."""
    missing=~sql.mask(x)[...,None]&reports[:,None]
    if errors is None:
        return np.ldexp(1.,-np.bitwise_count(missing).astype(np.int16)).mean(-1)
    return ((missing[:,:,None]&errors[...,None])==0).mean((2,3))
