"""38C. Score edits with the old fitted covariance or after refitting it."""

import numpy as np


def flatten(x):
    return x.reshape(-1,x.shape[-1])


def gather(y, index):
    return np.take_along_axis(y, index[...,None,None], axis=1)


def fit(x, y, ridge):
    """x,y have shape (vendor, pair, view, feature). y is in proposed order."""
    if x.ndim!=4 or y.shape!=x.shape or ridge<=0 or not np.isfinite(ridge):
        raise ValueError("paired matrices and positive ridge required")
    def matrix(z):
        a = flatten(z)
        return a.T@a/2+ridge*np.eye(a.shape[-1])
    return np.stack([matrix(x+y), matrix(x-y)])


def metric(inverses):
    return inverses[1]-inverses[0]


def pair_scores(x, y, weight):
    """Score all matchings of rows, adding evidence across views."""
    n = x.shape[1]
    z = (x@weight).reshape(len(x), n, -1)
    return z @ y.reshape(len(x), n, -1).swapaxes(1,2)


def costs(x, y, inverse):
    """Each row of results scores a swap within one vendor. Positive favors staying."""
    i,j = np.triu_indices(x.shape[1],1)
    a,b = (x[:,i]-x[:,j])/2, (y[:,i]-y[:,j])/2
    factors = np.concatenate([a+b, a-b], axis=-2)
    k = factors.shape[-2]
    signs = np.repeat([-1.,1.], k//2)
    def change(p, sign):
        c = (factors@p) @ factors.swapaxes(-1,-2)
        z = c*sign
        det, val = np.linalg.slogdet(z + np.eye(k))
        if not np.all(det==1) or not np.isfinite(val).all():
            raise ArithmeticError("invalid covariance update")
        return np.trace(z, axis1=-2, axis2=-1), val
    a, b = change(inverse[0], signs)
    c, d = change(inverse[1], -signs)
    return a+c, b+d


def matrix_score(covs):
    sign, value = np.linalg.slogdet(covs)
    if not np.all(sign==1):
        raise ValueError("expected positive definite covariances")
    return float(value.sum())


def swaps(order, y, flags):
    """Apply one indicated transposition per vendor. Negative index abstains."""
    a,b = np.triu_indices(order.shape[1],1)
    out = order.copy()
    rows, = np.nonzero(flags>=0)
    left, right = a[flags[rows]], b[flags[rows]]
    out[rows,left], out[rows,right] = order[rows,right], order[rows,left]
    return out,gather(y,out)
