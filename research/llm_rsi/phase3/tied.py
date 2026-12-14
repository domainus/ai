"""One shared scatter and one assumed correlation for both views of a match."""

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax

from . import refit as f


def pool(scatter, rho):
    if not 0 <= rho < 1:
        raise ValueError("interior or zero correlation required")
    a, b = scatter
    return ((1-rho)*a + (1+rho)*b)/2


def estimate(scatter, maximum=.99):
    """Constrained optimum along the one-dimensional log likelihood."""
    a, b = scatter
    h = eigh(a-b, a+b, eigvals_only=True)
    if not 0 < maximum < 1:
        raise ValueError("maximum")
    lo, hi = 0., maximum
    for _ in range(36):
        mid = (lo+hi)/2
        if np.sum((mid-h)/(1-mid*h)) < 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def det_ratio(h, weights):
    sign, gain = np.linalg.slogdet(np.eye(h.shape[-1])+h*weights)
    if not ((sign == 1).all() and np.isfinite(gain).all()):
        raise ArithmeticError("invalid mixture")
    return gain


def evaluate(x, old, scatter, rho):
    """Evaluate all transpositions of old, including changes in both views."""
    inv = np.linalg.inv(pool(scatter, rho))
    i,j = np.triu_indices(x.shape[1],1)
    u = (x[:,i]-x[:,j])/2
    v = (old[:,i]-old[:,j])/2
    rows = np.concatenate([u+v,u-v],axis=-2)
    h = rows @ inv @ rows.swapaxes(-2,-1)
    cost = det_ratio(h, rho*np.repeat([1.,-1.],x.shape[-2]))
    return cost, inv


def classify(x, y, order, lam, rho=None):
    old = f.gather(y,order)
    scat = f.fit(x,old,lam)
    if rho is None:
        rho = estimate(scat)
    cost,inv = evaluate(x,old,scat,rho)
    n = f.flatten(x).shape[0]
    post = softmax(-n*np.column_stack([np.zeros(len(x)),cost]),axis=1)
    winner = np.argmax(post,axis=1)
    alt = f.swaps(order,y,winner-1)[0]
    return alt,post.max(1),rho,inv


def prediction(m,d,r,rho,draws,key):
    """Simple known-correlation alternatives, exact invariant likelihood.

    Return the log likelihood ratio and the score derivatives at null.
    """
    if not (0 < rho < 1 and 0 < d and 0 < 2*r <= m and m%2 == 0 and draws>0):
        raise ValueError("nondegenerate design")
    if d>=m:
        return np.zeros(draws),np.zeros(draws)
    rng=np.random.default_rng(key)
    direction=np.repeat([1.,-1.],r)
    scale=np.exp(2*np.arctanh(rho)*direction)-1
    gains,variances=[],[]
    for i in range(0,draws,512):
        q=np.linalg.qr(rng.normal(size=(min(512,draws-i),m,2*r)))[0]
        h=q[:,:d].swapaxes(-1,-2)@q[:,:d]
        gains.append(det_ratio(h,scale)*m/2)
        diag=np.trace(h,axis1=1,axis2=2)
        cross=np.sum(h**2*direction[None,:,None]*direction,axis=(1,2))
        variances.append(diag-cross)
    return np.concatenate(gains),np.concatenate(variances)


def information(m,d,r):
    """KL as a fraction of the known-shape KL in the small-correlation limit."""
    if not (m>=2 and 0 < 2*r <= m and d>0):
        raise ValueError("dimensions")
    return m*max(m-d,0)/((m-1)*(m+2))
