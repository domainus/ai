"""One result per transaction. Vendors are independent under the working model."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import lesson_bit as bit, lesson_rule as rule, lesson_train as train


def information(x,eps):
    """Fisher multiplier for a log probability gradient."""
    x=np.asarray(x,dtype=float)
    return bit.value(x*x,x,eps)


def threshold(eps):
    """Bisection for two equally informative orthogonal scores of equal mass."""
    a=bit.offset(eps)
    lo,hi=2**-.5,1.
    for _ in range(55):
        x=(lo+hi)/2
        if a*(2*x*x-1)>x*x*(1-x)**2:
            hi=x
        else:
            lo=x
    return hi


def gram(data,delta):
    """Cross-vendor inner products without storing any 128 by 128 derivatives."""
    y,u,z,v,_=data
    a=(delta[...,None]*z).sum(1)
    b=(delta[...,None]*v).sum(1)
    cross=(y@a.T)*(b@u.T)
    return (y@y.T)*(b@b.T)+(u@u.T)*(a@a.T)+cross+cross.T


def market(mass,g,eps,mode="both"):
    """One split per vendor. Prices omit the common squared inverse temperature."""
    b=len(mass)//2
    if (len(mass)!=2*b or g.shape!=(2*b,2*b) or mode not in ("both","pairs","single")
            or not np.all((mass>0)&(mass<1))):
        raise ValueError("invalid split market")
    a=bit.offset(eps)
    z=np.diag(g)
    single=z/(a+mass*(1-mass))
    fee=np.maximum(single[:b,None],single[None,b:])
    choice=(single[:b,None]<single[None,b:]).astype(int)
    if mode=="single":
        return fee,choice,single
    if mode=="pairs":
        fee.fill(-np.inf)
    for m in range(4):
        x=mass[:b,None]
        y=mass[None,b:]
        if m&1:
            x=1-x
        if m&2:
            y=1-y
        v=x*y
        sign=-1 if m in (1,2) else 1
        fi=(y*y*z[:b,None]+x*x*z[None,b:]+2*sign*v*g[:b,b:])/(a+v*(1-v))
        choice[fi>fee]=m+2
        fee=np.maximum(fee,fi)
    return fee,choice,single


def assignment(fee,budget):
    """Every dummy must match a real vertex, leaving exactly budget real edges."""
    b=len(fee)
    if not 0<budget<=b or fee.shape!=(b,b):
        raise ValueError("infeasible service budget")
    n=2*b-budget
    a=np.zeros((n,n))
    a[:b,:b]=fee
    a[b:,b:]=-np.inf
    u,v=linear_sum_assignment(a,maximize=True)
    valid=(u<b)&(v<b)
    return u[valid],v[valid]


@dataclass(frozen=True)
class Batch:
    rows: np.ndarray
    events: np.ndarray
    price: float
    baseline: float

    def __post_init__(self):
        used=~self.events.all(-1)
        if (self.events.ndim!=3 or self.events.dtype.kind!="b" or
                self.rows.dtype.kind not in "iu" or self.rows.shape!=used.shape or
                self.rows.shape[1]!=2 or self.rows.min()<0 or
                np.unique(self.rows).size!=self.rows.size or not used.any(-1).all() or
                not self.events.any(-1).all()):
            raise ValueError("invalid transaction")

    def answer(self,y,coins,eps):
        # Both insert attempts run. Only the combined verdict can be flipped.
        hits=np.take_along_axis(self.events,y[self.rows,None],axis=2)[:,:,0]
        return hits.all(1)^(coins[:len(hits),0]<eps)

    def record(self,answers):
        tested=(~self.events.all(-1)).all(-1)
        return dict(rows=self.rows.tolist(),masks=(self.events@(1<<np.arange(self.events.shape[-1]))).tolist(),
                    answers=answers.astype(int).tolist(),pairs=int(tested.sum()),
                    price=self.price,baseline=self.baseline)


def queries(data,w,eps,mode="both",budget=64):
    p=train.distribution(data,w)
    if p.min()<=0:
        raise ArithmeticError("zero softmax mass")
    g=rule.gram(data)
    _,axis=bit.principal(p,g)
    cuts,_=bit.leading(p,bit.weighted(p,g),eps,axis)
    mass=(p*cuts).sum(1)
    delta=p*(cuts-mass[:,None])
    fee,choice,single=market(mass,gram(data,delta),eps,mode)
    left,right=assignment(fee,budget)
    code=choice[left,right]
    flips=np.column_stack([code==3,code>=4])
    flips[:,0]|=code==5
    pick=np.column_stack([code!=1,code!=0])
    rows=np.column_stack([left,right+len(fee)])
    events=cuts[rows]^flips[...,None]
    events[~pick]=True
    return Batch(rows,events,float(fee[left,right].sum()),float(np.sort(single)[-budget:].sum()))


def observe(data,q,answers,eps):
    return tuple(x[q.rows.ravel()] for x in data),q.events,answers,eps


def loss(batch,w):
    """Negative log likelihood of transaction bits and exact derivative."""
    data,e,z,eps=batch
    p=train.distribution(data,w).reshape(e.shape)
    active=~e.all(-1)
    mass=np.where(active,(p*e).sum(-1),1.)
    prob=eps+(1-2*eps)*mass.prod(1)
    like=np.where(z,prob,1-prob)
    if np.any(like<=0):
        raise ArithmeticError("impossible transaction")
    a=(1-2*eps)*np.where(z,-1.,1.)/like
    residual=(a[:,None]*mass[:,::-1])[...,None]*p*(e-mass[...,None])
    return -np.log(like).sum(),rule.backward(data,residual.reshape(-1,e.shape[-1]))*train.SCALE
