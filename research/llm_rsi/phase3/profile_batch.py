"""One school of equal-size public pairs. Hidden witnesses stay outside the recurrence."""
from dataclasses import dataclass

import numpy as np

from . import crew, dialect_law as law, profile_bp as bp
from .domain import seed


def length(v):
    return np.linalg.norm(v,axis=-1)


def dot(u,v):
    return np.sum(u*v,axis=-1)


def unit(a):
    return a/np.maximum(length(a)[...,None],1e-9)


def maps(stat):
    """Batched partial factors with the same cutoff as 19A."""
    x,w,y=np.linalg.svd(stat,full_matrices=False)
    return (x*(w[:,None,:]>1e-9))@y


def one_school(key, rotation, b, r, m, n):
    pairs=[law.draw(seed(key,i),rotation,(b,r,m)) for i in range(n)]
    return School([e for e,_ in pairs]),np.stack([y for _,(_,y,_) in pairs])


@dataclass
class School:
    pairs: list

    def __post_init__(self):
        dest=[e.new for e in self.pairs]
        self.n=len(dest)
        self.b=dest[0].b
        self.z=np.stack([g.z for g in dest])
        self.workers,self.d=self.z.shape[1:]
        self.jobs=np.stack([crew.rows_of(g.x)+i*g.x.shape[1] for i,g in enumerate(dest)])
        self.old=np.stack([e.source for e in self.pairs])
        self.rho=np.array([g.rho for g in dest])
        self.old_rho=np.array([e.old.rho for e in self.pairs])
        self.ratio=np.stack([bp.log_ratio(g) for g in dest])
        self.den=self.d/4+self.rho
        self.vector=self.old/(self.old_rho+self.d/4)[:,None]

    def project(self,w):
        return (self.z@w[...,None]).squeeze(-1)

    def summary(self,p):
        return (p[:,None,:]@self.z).squeeze(1)

    def from_accepted(self,y,take):
        a=np.zeros((self.n,self.d))
        for i in np.flatnonzero(take):
            a[i]=self.pairs[i].new.summary(y[i])
        return a

    def evidence(self,h,sweeps):
        """Independent damped messages, with separate normalizations for each matrix."""
        jobs=self.jobs
        w=np.exp(np.clip(h,-6.,6.))
        messages=np.ones(jobs.shape)
        for k in range(sweeps+1):
            flow=(w*messages.prod(2))[...,None]/messages
            tot=np.bincount(jobs.ravel(), flow.ravel())[jobs]
            if k==sweeps:
                return (flow/tot).mean(2)
            raw=1./np.maximum(tot-flow,1e-5)
            scale=np.exp(np.log(raw).mean((1,2),keepdims=True))
            messages=np.sqrt(messages*np.clip(raw/scale,1e-4,1e4))
        raise ValueError("sweeps")

    def statistic(self,c):
        return c[:,:,None]*self.old[:,None,:]/(self.den+self.old_rho)[:,None,None]

    def transfer(self,c):
        """Exclude each pair from the current sum. Prior states may have indirect effects."""
        stat=self.statistic(c)
        return maps(stat.sum(0)-stat)

    def solve(self,field,starts=1,factor=2):
        w,work=zip(*(p.new.search(p.key,h,starts,factor)
                      for p,h in zip(self.pairs,field,strict=True)),strict=True)
        return np.stack(w),np.stack(work)
