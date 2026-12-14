"""Information in an individual swap at the square covariance boundary."""

import numpy as np
from scipy.linalg import eigh


def scale_bounds(n, d, r, rho):
    """Expected log determinant cost limits for common-shape Gaussian rows."""
    if not (0<r<min(n,d) and -1<rho<1):
        raise ValueError("need an interior contrast and nonsingular Gaussian")
    if n<=d:
        return (0.,0.)
    q = r*(n-r)*d*(n-d)/(n*(n-1)*(n+2))
    g = 4*rho**2/(1-rho**2)
    return 4*np.log1p(g/4)*q, g*q


def population(vectors, ids):
    """Second moments under a uniform role, two distinct aliases, no centering."""
    v = vectors[ids]
    roles, count, d = v.shape
    if roles<1 or count<2:
        raise ValueError("alias population")
    x = v.reshape(-1,d)
    s = v.sum(1)
    t = x.T@x/len(x)
    c = (s.T@s/len(x)-t)/(count-1)
    return t+c,t-c


def spectrum(plus, minus):
    lam = eigh(minus, plus, eigvals_only=True)
    if not np.all(lam>0):
        raise ArithmeticError("singular contrast")
    return lam


def compression(lam, q):
    """Conditional mean after cancelling independent log-volume terms in expectation."""
    def term(scale):
        return np.linalg.slogdet((q.swapaxes(-1,-2)*scale)@q)[1]
    return term(lam) + term(1/lam)


def reduced(lam, q, w, u, v):
    """Square case with shared contrasts u, v and two independent null spaces."""
    def volume(x, basis):
        return 2*np.linalg.slogdet(x@basis)[1]
    a = np.sqrt(lam)
    return volume(v*a,q)+volume(u/a,w)-volume(u,q)-volume(v,w)


def predict(lam, draws, r, key):
    """Independent panels. One random swap per panel."""
    rng = np.random.default_rng(key)
    if draws<2 or not 0<r<len(lam) or not np.all(lam>0):
        raise ValueError("invalid square experiment")
    size = (draws,len(lam),r)
    q,w = (np.linalg.qr(rng.normal(size=size))[0] for _ in range(2))
    u,v = (rng.normal(size=(draws,r,len(lam))) for _ in range(2))
    m = compression(lam,q)
    gain = reduced(lam,q,w,u,v)
    if not (np.isfinite(gain).all() and m.min()>=-1.e-10):
        raise ArithmeticError("invalid log-volume")
    def stats(values):
        return [float(values.mean()),float(values.std(ddof=1)/np.sqrt(draws))]
    return dict(expected=stats(m), actual=stats(gain), win=stats((gain>0).astype(float)))
