"""Price every shorter retry experiment from one public panel, with no new draws."""

from functools import lru_cache
from math import comb

import numpy as np

from . import retry_credit as rc


@lru_cache(128)
def kernels(B,k):
    """Columns multiply (1, contrast², hit/noise, miss/noise, 1)."""
    if not 1<=k<B:
        raise ValueError("attempts")
    out=np.zeros((B-k,B+1,5))
    for i,b in enumerate(range(k+1,B+1)):
        for m in range(B+1):
            for j,c in enumerate(rc.table(b,k)):
                p=comb(m,j)*comb(B-m,b-j)/comb(B,b)
                if not p:
                    continue
                out[i,m,0]+=p*(b if b-j>=k else (b-k+1)*(b+1)/(j+1))
                out[i,m,4]+=p*min(j,b-k+1)
                if c:
                    out[i,m,1:4]+=p*c*c*np.array([1.,1/j-1/m,1/(b-j)-1/(B-m)])
    out.flags.writeable=False
    return out


def moments(hit,score,k,work=None):
    """Average over every size-b subsample and order, b=k+1,...,B."""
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
    f=kernels(B,k)[:,hit.sum(1)]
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
