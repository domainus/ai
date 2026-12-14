"""Price every shorter retry experiment from one public panel, with no new draws."""

from functools import lru_cache
from math import comb

import numpy as np

from . import retry_credit as rc


def plans(B,m,k,b,pilot):
    """Yield probability, pilot hits, pilot misses, and fresh cap."""
    if not pilot:
        yield 1.,0,0,b
        return
    reach=1.
    for hits in range(pilot):
        prob=(m-hits)/(B-hits)
        if prob<1:
            yield reach*(1-prob),hits,1,b
        reach*=prob
        if not reach:
            return
    yield reach,pilot,0,k+1


@lru_cache(128)
def kernels(B,k,pilot=0):
    """Conditional coefficients for cost, second moment (3 terms), and paid hits."""
    if type(pilot) is not int or pilot<0 or not 1<=k<B-pilot:
        raise ValueError("attempts")
    out=np.zeros((B-k-pilot,B+1,5))
    for i,b in enumerate(range(k+1,B-pilot+1)):
        for m in range(B+1):
            row=out[i,m]
            for prior,u,v,h in plans(B,m,k,b,pilot):
                row[0]+=prior*(u+v)
                row[4]+=prior*u
                den=comb(B-u-v,h)
                for j,c in enumerate(rc.table(h,k)):
                    p=prior*comb(m-u,j)*comb(B-m-v,h-j)/den
                    if not p:
                        continue
                    row[0]+=p*(h if h-j>=k else (h-k+1)*(h+1)/(j+1))
                    row[4]+=p*min(j,h-k+1)
                    if c:
                        row[1:4]+=p*c*c*np.array([1.,1/j-1/m,1/(h-j)-1/(B-m)])
    out.flags.writeable=False
    return out


def moments(hit,score,k,work=None,pilot=0):
    """Average over every subsample and order, cap k+1,...,B-pilot on a pilot miss."""
    t,B=hit.shape
    if hit.dtype!=np.bool_ or score.ndim!=3 or score.shape[:2]!=hit.shape:
        raise ValueError("panel")
    def stats(mask):
        m=mask.sum(1)
        avg=(mask[...,None]*score).sum(1)/np.maximum(m,1)[:,None]
        var=(mask*np.square(score-avg[:,None,:]).sum(2)).sum(1)/np.maximum(m-1,1)
        return avg,var
    a,v=stats(hit)
    d,w=stats(~hit)
    features=np.stack([np.square(a-d).sum(1),v,w],1)
    f=kernels(B,k,pilot)[:,hit.sum(1)]
    cost=f[:,:,0]
    if work is not None:
        if work.shape!=hit.shape:
            raise ValueError("attempt prices")
        wins=f[:,:,4]
        def price(mask):
            return (work*mask).sum(1)/np.maximum(mask.sum(1),1)
        cost=wins*price(hit)+(cost-wins)*price(~hit)
    second=np.einsum("bti,ti->bt",f[:,:,1:4],features)
    grad=np.einsum("tb,tbd->td",rc.weights(hit,k),score)
    return cost,second,grad


def curve(cost,second,grad):
    """Unbiased when tasks are iid. Cross distinct tasks for the squared mean."""
    t=len(grad)
    if t<3 or cost.shape!=second.shape or cost.shape[1]!=t:
        raise ValueError("three tasks required")
    total=grad.sum(0)
    dots=grad@total-np.square(grad).sum(1)
    others=(dots.sum()-2*dots)/((t-1)*(t-2))
    v=(second.sum(1,keepdims=True)-second)/(t-1)-others
    return (cost*v).mean(1)
