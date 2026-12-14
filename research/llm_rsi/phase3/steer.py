"""41B. Teach a ridge logistic replacement using only its database queries."""

import numpy as np
from scipy.special import expit

from . import heir as h

f, a = h.f, h.shared.a
POOL, QUOTA, LESSONS = 768, 64, 512
PLANS = dict(batch=(64,), pair=(32,32), six=(32,16,8,4,2,2),
             even=(11,11,11,11,10,10), online=(1,)*64)


def basis(m):
    return np.column_stack((np.ones(len(m.left)),m.static))


def source(rooms, key, eps):
    data, log = h.observe(rooms,key,eps)
    _, x, y = h.shared.bank([m for m,_ in rooms],data)
    # The static columns and replies are identical at all depths.
    return f.fit(x[:len(y)//f.STEPS,:13],y[:len(y)//f.STEPS]), f.fit(x,y), log


def design(x, p, target, blocks, ask, *, variance=False):
    """Commit each block on predicted means, then correct with paid replies."""
    n, d = x.shape
    if (not blocks or sum(blocks) > n or any(type(b) is not int or b <= 0 for b in blocks)
            or p.shape != (n,) or target.shape != (d,) or not ((0 <= p) & (p <= 1)).all()
            or not np.isfinite(x).all() or not np.isfinite(target).all()):
        raise ValueError("invalid design")
    err = -f.PRIOR*target
    means = (p-expit(x@target))[:,None]*x
    cost = (means*means).sum(1)
    if variance:
        cost += p*(1-p)*(x*x).sum(1)
    picks, bits = [], []
    for size in blocks:
        batch = np.empty(size, dtype=int)
        for j in range(size):
            i = int(np.argmin(cost+2.*(means@err)))
            batch[j] = i
            cost[i] = np.inf
            err += means[i]
        reply = np.asarray(ask(batch.copy()))
        if reply.shape != (size,) or not ((reply == 0) | (reply == 1)).all():
            raise ValueError("need one bit per selected question")
        err += x[batch].T@(reply-p[batch])
        picks.extend(batch)
        bits.extend(reply)
    return np.array(picks), np.array(bits)


def replace(x, picks, bits):
    """Only a set of recipient feature rows and the replies survive the handoff."""
    # Stable order so a permutation of the same set cannot convey a message.
    order = np.argsort(picks)
    return f.fit(x[picks[order]],bits[order])


def residual(x, bits, target):
    return x.T@(bits-expit(x@target))-f.PRIOR*target


def run(x, p, prior, ask):
    out = {}
    for name, blocks in PLANS.items():
        out[name] = design(x,p,.3*prior,blocks,ask)
    for name in ("batch","six"):
        out[name+"65"] = design(x,p,.65*prior,PLANS[name],ask)
    for name, score in (("random",np.arange(len(x))), ("uncertain",abs(p-.5))):
        picks = np.argsort(score,kind="stable")[:QUOTA]
        out[name] = picks,ask(picks)
    return out
