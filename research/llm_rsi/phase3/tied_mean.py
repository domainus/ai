"""Mean swap cost of two separately fitted scatters at any sample size."""

import numpy as np
from scipy.linalg import eigh

from . import refit_law as law


def centered(vectors, ids):
    a,b = law.population(vectors,ids)
    mu = vectors[ids].mean(axis=(0,1))
    return a-2*np.outer(mu,mu),b


def projected(a,b,n,r,count,key):
    """Integrate weighted log-volume ratios over row-space projections."""
    rng = np.random.default_rng(key)
    d=len(a)
    if not (0<r<min(n,d) and count>1):
        raise ValueError("interior swaps required")
    q=np.linalg.qr(rng.normal(size=(count,n,r)))[0]
    if n>=d:
        lam=np.r_[eigh(b,a,eigvals_only=True),np.ones(n-d)]
        value=law.compression(lam,q)
    else:
        value=[]
        for basis in q:
            g=rng.normal(size=(d,n))
            lam=eigh(g.T@b@g,g.T@a@g,eigvals_only=True)
            value.append(law.compression(lam,basis))
        value=np.array(value)
    return [float(value.mean()),float(value.std(ddof=1)/np.sqrt(count))]


def direct(a,b,n,r,count,key):
    rng=np.random.default_rng(key)
    basis=np.linalg.cholesky(np.stack([a,b]))
    def cost(x):
        y=x if n>=len(a) else x.swapaxes(-1,-2)
        t=np.linalg.qr(y,mode="r")
        return 2*np.log(np.abs(t.diagonal(axis1=-2,axis2=-1))).sum(axis=(1,2))
    values=[]
    for i in range(0,count,128):
        x=rng.normal(size=(min(count-i,128),2,n,len(a)))@basis.swapaxes(-1,-2)
        before=cost(x)
        x[:,:,:r]=x[:,::-1,:r].copy()
        values.append(cost(x)-before)
    z=np.concatenate(values)
    return [float(z.mean()),float(z.std(ddof=1)/np.sqrt(count))]
