"""Shift-invariant retry credit and its exact cost for independent attempts."""

from functools import lru_cache
from math import comb, exp, expm1, factorial, fsum, isfinite, log, log1p

import numpy as np


@lru_cache(128)
def table(b,k):
    """Coefficient on the difference of success and failure score means."""
    if type(b) is not int or type(k) is not int or not 1<=k<b:
        raise ValueError("need at least k+1 attempts")
    den=(b-k)*comb(b,k)
    out=np.array([k*m*comb(b-m,k)/den for m in range(b+1)])
    out.flags.writeable=False
    return out


def weights(hit,k):
    """One weight per attempt. Dot each row with the score vectors, then average."""
    if hit.ndim!=2 or hit.dtype!=np.bool_:
        raise ValueError("binary outcomes")
    b=hit.shape[1]
    m=hit.sum(1,keepdims=True)
    factor=table(b,k)[m]
    return factor*np.where(hit,1/np.maximum(m,1),-1/np.maximum(b-m,1))


def stops(hit,k):
    """Cost to compute the same credit, when the remaining draws can be skipped."""
    if hit.ndim!=2 or hit.dtype!=np.bool_:
        raise ValueError("binary outcomes")
    b=hit.shape[1]
    table(b,k)
    return 1+np.count_nonzero(hit[:,:-1].cumsum(1)<=b-k,axis=1)


def moment(b,k,p,signal=1.,pos=0.,neg=0.):
    """Cost, coefficient expectation, trace of conditional covariance."""
    c=table(b,k)
    if not 0<=p<=1 or not all(isfinite(u) and u>=0 for u in (signal,pos,neg)):
        raise ValueError("probability or moment")
    if p==0 or p==1:
        return (b if not p else b-k+1),0.,0.
    ln,lnq=log(p),log1p(-p)
    mean=k*p*exp(k*lnq)
    terms=[]
    cost=[]
    for m in range(b+1):
        chance=exp(log(comb(b,m))+m*ln+(b-m)*lnq)
        term=signal*(c[m]-mean)**2
        if 0<m<b:
            term+=c[m]**2*(pos/m+neg/(b-m))
        terms.append(chance*term)
        cost.append(chance*(b if m<=b-k else (b-k+1)*(b+1)/(m+1)))
    return fsum(cost),mean,fsum(terms)


def limit(lam,ratio,signal=1.,pos=0.,tasks=0.):
    """Large k, p=lam/k, b/k=ratio. At 1 use b=k+1, including early exit."""
    if not isfinite(lam) or not lam>0 or not ratio>=1 or not all(isfinite(u) and u>=0 for u in (signal,pos,tasks)):
        raise ValueError("rate, horizon or moment")
    if ratio==float("inf"):
        if tasks:
            return float("inf")
        return lam*exp(-2*lam)*(signal*(lam-1)**2+pos)
    a=lam/ratio
    time=ratio if ratio>1 else -2*expm1(-lam)/lam-exp(-lam)
    if a<.01:
        disp=a*exp(-2*lam)*fsum((lam-j)**2*a**(j-1)/factorial(j) for j in range(1,10))
    else:
        disp=(a+(lam-a)**2)*exp(-2*lam+a)-lam**2*exp(-2*lam)
    return time*(tasks+signal*disp+pos*a*exp(-2*lam+a))
