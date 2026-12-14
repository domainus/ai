"""Learn a linear credit rule from independent compiler jobs."""

from dataclasses import dataclass

import numpy as np


def moments(samples, size=None):
    """Unbiased batch Gram A and independent-jobs Gram F for fixed policy."""
    x = np.asarray(samples,float)
    if x.ndim!=3:
        raise ValueError("expected job, recipe, coordinate")
    n = len(x)
    m = n if size is None else size
    if n<2 or not isinstance(m,int) or not 1<=m<=n:
        raise ValueError("need two independent jobs and size <= available jobs")
    mu = x.mean(0)
    dev = (x-mu).transpose(1,0,2).reshape(len(mu),-1)
    cov = dev@dev.T/(n-1)
    f = mu@mu.T-cov/n
    return f+cov/m, f


def unit(w):
    norm=np.linalg.norm(w)
    if not np.isfinite(norm) or norm<1.e-12:
        raise ValueError("empty signal")
    return w/norm


@dataclass
class Panel:
    a: np.ndarray
    f: np.ndarray

    @classmethod
    def empty(cls,n):
        return cls(np.zeros((n,n)),np.zeros((n,n)))

    def add(self,panel):
        self.a+=panel.a
        self.f+=panel.f

    def operator(self,ridge=.01):
        """Fit to any incoming grade. Cut negative empirical signal modes."""
        size=len(self.a)
        if ridge<=0 or self.a.trace()<=0:
            raise ValueError("need work and positive ridge")
        u=np.linalg.cholesky(self.a+np.eye(size)*(ridge*self.a.trace()/size))
        v=np.linalg.inv(u)
        e,q=np.linalg.eigh(v@self.f@v.T)
        return (v.T@q*np.maximum(e,0))@q.T@u.T,e

    def assess(self,rule,goal):
        a=float(rule@self.a@rule)
        b=float(rule@self.f@goal)
        c=float(goal@self.f@goal)
        return {"square":a,"cross":b,"target":c,"signal":float(rule@self.f@rule)}
