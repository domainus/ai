"""A three-component check for gradient signal beyond the old solution."""

import numpy as np

from . import carry_rule as r


def frame(log):
    vals, vec = np.linalg.eigh(log)
    if np.any(np.diff(vals) <= 1.e-10) or abs(vals.sum()) > 1.e-8:
        raise ValueError("need a traceless teacher with distinct eigenvalues")
    return vals, vec


def parts(h, vals):
    """h is already in the teacher basis. The old direction is a single ray's span."""
    diagonal = np.eye(len(vals))*h
    ray = np.diag(r.unit(vals))
    old = (diagonal*ray).sum(axis=(-2,-1), keepdims=True)*ray
    return old, diagonal-old, h-diagonal


def filter_gradient(log, h, weights):
    vals, vec = frame(log)
    decomp = parts(vec.T@h@vec, vals)
    new = sum(w*g for w,g in zip(weights, decomp, strict=True))
    return r.axis(vec @ new @ vec.T)


def energy(h):
    """Unbiased signal and total for independent, identically distributed panels."""
    if len(h)<2:
        raise ValueError("replicates required")
    total = (h*h).sum(0)/len(h)
    signal = (len(h)*h.mean(0)**2 - total)/(len(h)-1)
    return signal, total


def inspect(log, h):
    vals, vec = frame(log)
    z = vec.T @ h @ vec
    groups = [energy(p) for p in parts(z, vals)]
    signal, total = np.array([[s.sum(), b.sum()] for s,b in groups]).T
    fitted = np.clip(np.divide(signal, total, out=np.zeros_like(total), where=total>0), 0, 1)
    def score(a,b,w):
        norm = np.sqrt((w**2*b).sum())
        return float((w*a).sum() / norm) if norm else 0.
    raw, observed = energy(z)
    full = r.multiplier(vals[:,None]-vals[None,:])
    return dict(signal=signal.tolist(), total=total.tolist(), fit=fitted.tolist(),
                raw=score(raw,observed,1.), inflated=score(raw,observed,full),
                old=score(signal,total,np.array([1,0,0])),
                diagonal=score(signal,total,np.array([1,1,0])),
                shrink=score(signal,total,np.array(GAINS)),
                optimum=score(signal,total,fitted))


GAINS = (1., .65, .04)


def transport(log, teacher, h):
    """Apply the external left rule in P space, then pull back at the recipient."""
    vals, v = np.linalg.eigh(log)
    x = np.exp(vals - vals.max())
    inv = 2*r.multiplier(vals[:,None]-vals[None,:]) / (x[:,None]+x[None,:])
    raw = r.sym(r.weight(teacher) @ h)
    return r.axis(v @ ((v.T @ raw @ v)*inv) @ v.T)
