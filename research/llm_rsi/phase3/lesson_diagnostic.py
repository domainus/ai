"""Post-fit diagnostics. The learner and the test writers do not import this module."""

import numpy as np

from . import lesson_train as t


def alignment(p,g,sets,truth,eps):
    """Model Fisher prediction and true inner product averaged over the bit error."""
    mass=(p*sets).sum(1)
    prob=eps+(1-2*eps)*mass
    d=p*(sets-mass[:,None])*(1-2*eps)
    noise=prob*(1-prob)
    if np.any(noise<=0):
        raise ArithmeticError("degenerate cut")
    target=np.eye(t.N)[truth]-p
    true_prob=eps+(1-2*eps)*sets[np.arange(len(p)),truth]
    mean=d*((true_prob-prob)/noise)[:,None]
    model=d/np.sqrt(noise[:,None])
    def dot(v,u):
        return np.einsum("bi,bij,bj->b",v,g,u)
    return np.array([dot(model,model),dot(target,mean),dot(target,target)])


def test(rooms,basis,eps,path):
    rows=[]
    for room,w in zip(rooms,path[:-1],strict=True):
        data,g,_=room.prepare("live",basis,eps)
        p=t.distribution(data,w)
        a=t.bit.weighted(p,g)
        lam,v=t.bit.principal(p,g)
        low,_=t.bit.sharpness(p,v,eps)
        high=lam/(1+4*t.bit.offset(eps))
        _,fast=t.bit.leading(p,a,eps,v)
        _,best=t.bit.exact(p,a,eps)
        if (np.min(best)<=0 or (lam*low>fast+1.e-8).any() or
                (fast>best+1.e-8).any() or (best>high+1.e-8).any()):
            raise ArithmeticError("violated one-bit bounds")
        ratios=fast/best
        stat=dict(ratio=ratios.mean(),worst=ratios.min(),exact=np.isclose(best,fast).mean(),
                  upper=(best/high).mean(),floor=low.mean(),peak=p.max())
        for arm in ("live","half","random"):
            probe=t.choose(data,w,g,eps,room.key,arm)
            i=probe.rows
            stat[arm]=alignment(p[i],g[i],probe.sets[:,0],room.names[2][i],eps).mean(1).tolist()
        rows.append(stat)
    return rows


def check(records):
    def mean(k):
        return np.mean([r[k] for r in records],axis=0)
    predicted,actual,energy=mean("live")
    return dict(cheap=bool(mean("ratio")>=.98),
                biased=bool(actual>=1.15*predicted),
                informative=bool(actual>=.30*energy and actual>2*mean("random")[1]))
