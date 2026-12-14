"""38E. Learn to weight guesses before letting them teach other companies."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from .carry_rule import tr, task


def balance(scores):
    p = softmax(scores, axis=-1)
    for _ in range(6):
        p /= p.sum(-2, keepdims=True)
        p /= p.sum(-1, keepdims=True)
    return p


def scatter(x, z, w):
    """Return T and C. T ± C is the actual weighted sum/difference scatter."""
    b, _, _, d = x.shape
    mass = w.sum((1, 2, 3))
    if (mass<=0).any() or (w<0).any() or not np.isfinite(mass).all():
        raise ValueError("weight mass")
    scale = d / (2*mass[:, None, None])
    def flat(a):
        return a.reshape(b, -1, d)
    def moment(a, mass):
        return tr(flat(a)) @ flat(a * mass[..., None])
    t = moment(x, w.sum(-1)) + moment(z, w.sum(-2))
    c = tr(flat(x)) @ flat(w @ z)
    return scale*t, scale*(c+tr(c))


def peers(a):
    if len(a) < 2:
        raise ValueError("empty teaching set")
    return (a.sum(0)-a)/(len(a)-1)


def metric(t, c, ridge=.2, read=False):
    d = c.shape[-1]
    u = np.linalg.inv(t-c+ridge*np.eye(d))
    w = u @ (c if read else t+c) @ u
    return w*np.sqrt(d)/np.linalg.norm(w, axis=(-2, -1), keepdims=True)


def gap(s):
    ranks = np.partition(s, -2, axis=-1)
    best, next_best = ranks[..., -1:], ranks[..., -2:-1]
    return s - np.where(s == best, next_best, best)


def features(x, z, p, base, sc):
    """Only relative evidence from the current teaching state. No role coordinates."""
    a, b = x@p, z@p
    def length(u, v):
        return np.sqrt(np.maximum(1.e-8, (u*v).sum(-1)))
    u, v = length(x, a)[..., None], length(z, b)[..., None, :]
    aligned = sc/u/v
    product = a@tr(b)
    cosine = product/length(a,a)[...,None]/length(b,b)[...,None,:]
    items = [sc, base, product, aligned, cosine, (u+v)*.5, np.abs(u-v)]
    for raw in (sc, base, aligned):
        row, column = gap(raw), tr(gap(tr(raw)))
        items.extend([balance(25*raw), row+column, np.abs(row-column),
                      np.maximum(row,column)**2, raw**2])
    return np.stack(items, axis=-1)


def lesson(f, chosen):
    return np.take_along_axis(f, chosen[..., None, None], axis=-2).reshape(chosen.size, -1)


def fit(history, eps):
    """Penalized conditional log likelihood of a collision bit subject to a flip."""
    x = np.concatenate([f for f,_ in history])
    y = np.concatenate([y for _,y in history]).astype(float)
    loc = x.mean(0)
    scale = np.maximum(.005, x.std(0))
    z = np.column_stack([np.ones(len(x)), (x-loc)/scale])
    def loss(w):
        r = z@w
        sign = 2*y-1
        a = expit(sign*r)
        b = eps+(1-2*eps)*a
        if eps:
            ll = -np.log(b)
            err = -sign*(1-2*eps)*a*(1-a)/b
        else:
            ll = np.logaddexp(0., -sign*r)
            err = -sign*(1-a)
        return ll.sum()+5*(w@w), err@z+10*w
    out = minimize(loss, np.zeros(z.shape[1]), jac=True, method="BFGS")
    if not np.isfinite(out.fun) or np.linalg.norm(out.jac, ord=np.inf) > .001:
        raise ArithmeticError(out.message)
    weights = out.x[1:]/scale
    return np.r_[out.x[0]-loc@weights, weights]


def weights(rule, f, score):
    if rule is None:
        return balance(40*score)
    if isinstance(rule, str):
        if rule == "hard":
            return np.eye(score.shape[-1])[task.decode(score)]
        if rule == "cold":
            return balance(80*score)
        if rule == "warm":
            return balance(20*score)
        raise ValueError("unknown policy")
    return balance(2*(f@rule[1:] + rule[0]))


def rollout(x, z, rule, collect=None, rounds=6):
    """Collect can observe the decisions but cannot return data to this pupil."""
    p = np.eye(x.shape[-1])
    base = x@tr(z)
    for j in range(rounds+1):
        score = (x@p)@tr(z)
        f = features(x,z,p,base,score)
        w = weights(rule, f, score)
        if collect is not None:
            collect(j, score, f, w)
        t,c = scatter(x,z,w)
        if j < rounds:
            p = metric(peers(t),peers(c))[:,None]
    return metric(t.mean(0),c.mean(0),.15,read=True)
