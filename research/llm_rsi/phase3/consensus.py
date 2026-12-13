"""Shared hidden calibration success. Joint word decoder and finite bounds."""
from math import comb, log

import numpy as np

from .nomination import K, M, N, P, binomial


def information(k,h,p=P):
    """One-reference log likelihood mean and variance under the planted law."""
    if type(k) is not int or k<0 or not 0<=h<=1 or not 0<p<1:
        raise ValueError("channel")
    if not k or not h:
        return 0.,0.
    if h==1:
        return -k*log(p),0.
    q = p**k
    z = (1-h)*q+h
    up,down = log(z/q),log(1-h)
    return z*up+(1-z)*down,z*(1-z)*(up-down)**2


def block_counts(bits):
    """All word scores, in lexicographic order, for small public panels."""
    if bits.ndim!=4 or bits.dtype!=np.bool_ or min(bits.shape)<1:
        raise ValueError("binary panels required")
    batch,k,m,n = bits.shape
    if n>64 or m**k>2**20:
        raise ValueError("exhaustive budget")
    words = np.packbits(bits,axis=-1,bitorder="little")
    aligned = np.zeros((batch,k,m,8),np.uint8)
    aligned[...,:words.shape[-1]] = words
    rows = aligned.view(np.uint64)[...,0]
    value = rows[:,0]
    for site in range(1,k):
        value = (value[:,:,None]&rows[:,site,None,:]).reshape(batch,-1)
    return np.bitwise_count(value).reshape((batch,)+(m,)*k)


def marginal(counts,multiplier):
    """Marginals for weights proportional to exp(multiplier * count), or MAP ties."""
    if counts.ndim<2:
        raise ValueError("counts")
    axes = tuple(range(1,counts.ndim))
    best = counts.max(axis=axes,keepdims=True)
    if multiplier is None:
        mass = counts==best
    else:
        if not np.all(np.isfinite(multiplier)) or np.any(np.asarray(multiplier)<0):
            raise ValueError("multiplier")
        delta = counts.astype(float)-best
        mass = np.exp(delta*np.broadcast_to(multiplier,(len(counts),)).reshape(
            (len(counts),)+(1,)*len(axes)))
    total = mass.sum(axis=axes)
    result = [mass.sum(axis=tuple(j for j in axes if j!=i)) for i in axes]
    return np.stack(result,1)/total[:,None,None]


def true_counts(n,k,p,j):
    return np.pad(binomial(n-j,p**k),(j,0))


def null_test(n,k,p,m):
    """Best fractional acceptance as a function of C at null cost m**(-k)."""
    left = m**(-k)
    size = binomial(n,p**k)
    values = np.zeros(n+1)
    for c in range(n,-1,-1):
        if left<=0:
            break
        values[c] = min(1.,left/size[c])
        left -= values[c]*size[c]
    return values


def log_wins(n,rate,priority,start):
    """Sum the short tail directly. A tiny loss can have enormous multiplicity."""
    b = np.zeros((n+1,n+1))
    for ell in range(n+1):
        b[ell,:ell+1] = binomial(ell,rate)
    for c in range(start,n+1):
        tie = b[c:,c,None]
        win = b[c:,:c].sum(1,keepdims=True)+tie*priority
        loss = b[c:,c+1:].sum(1,keepdims=True)+tie*(1.-priority)
        logs = np.log(win)
        np.log1p(-loss,out=logs,where=loss<.5)
        yield c,logs


def lower(n,k,p,m,grid=256):
    """Condition on the planted count. Positive association and Jensen, left sum."""
    priority = np.arange(grid)/grid
    out = np.zeros((n+1,grid))
    for t in range(1,k+1):
        num = comb(k,t)*(m-1)**t
        cond = 1. if t==k else (p**(k-t)-p**k)/(1-p**k)
        for c,logwin in log_wins(n,p**t,priority,1):
            mass = np.asarray(binomial(n-c,cond))
            out[c] += num*(mass@logwin)
    out[0] = -np.inf
    return np.exp(out).mean(axis=-1)


def single_upper(n,k,p,m,grid=256):
    """Every one-site rival must lose. Multinomial negative dependence, right sum."""
    priority = np.arange(1,grid+1)/grid
    cond = 1. if k==1 else p**(k-1)*(1-p)/(1.-p**k)
    out = np.zeros(n+1)
    for c,logwin in log_wins(n,p,priority,0):
        mass = np.asarray(binomial(n-c,cond))
        out[c] = ((mass@np.exp(logwin*(m-1)))**k).mean()
    return out


def bounds(n=N,k=K,p=P,m=M,grid=256):
    """Rows indexed by number of successful nominations. Floating evaluation only."""
    if not 1<=n<=64 or not 1<=k<=8 or not 2<=m<=256 or not 0<p<1 or grid<1:
        raise ValueError("bounds")
    if not (p**k)**n>0 or not (1.-p)**n>0:
        raise ArithmeticError("underflow")
    kernel = np.stack([true_counts(n,k,p,j) for j in range(n+1)])
    lower_rate = kernel@lower(n,k,p,m,grid)
    upper_rate = np.minimum(kernel@single_upper(n,k,p,m,grid),kernel@null_test(n,k,p,m))
    return np.stack([lower_rate,upper_rate],1)
