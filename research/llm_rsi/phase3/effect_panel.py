"""SQL planning episodes and a population of freshly initialized algorithm challenges."""

from dataclasses import dataclass
import numpy as np

from . import breed_sql as sql, tutor_effect as fx
from .domain import seed


@dataclass(frozen=True)
class Workshop:
    shop: sql.Shop
    scores: np.ndarray
    mode: str

    def apply(self,w):
        # Same weights across workshops, or a leading batch axis of length B.
        priority=w@self.scores
        return sql.mask(fx.top(priority,self.shop.cost)).T

    def rate(self,w):
        choices=self.apply(w)
        return sql.quality(self.shop,choices[...,None],self.mode)[...,0].mean(1)


def portfolio(s,book,key,mode):
    x=fx.interventions(key,len(s.start),s.n,s.cost)
    y=sql.rate(sql.mask(x)[None],s.practice,s.fit_errors if mode=="blind" else None)[0]
    return Workshop(s,fx.run(x,y,book),mode)


def practice(key,size,k,book,mode):
    s=sql.shop(seed(key,"queries"),36,k,14,size)
    return portfolio(s,book,seed(key,"assignments"),mode)


def starting(key,dimension,cost):
    return fx.interventions(seed("entry",key),1,dimension,cost,m=1)[0,0]


@dataclass(frozen=True)
class School:
    # Each fresh optimizer begins with a supplied set of active routines.
    learner: np.ndarray
    x: np.ndarray
    y: np.ndarray
    active: int

    def revise(self,teachers):
        return fx.top(teachers@self.learner,self.active)


def student(key,code,n,cost,size,k,teachers,mode):
    """The donor sees only random configurations and their aggregate scores."""
    indices=np.random.default_rng(seed(key,"coordinates")).permutation(len(code))[:n]
    book=code[indices]
    initial=starting(key,n,cost)
    x=fx.interventions(seed(key,"variants"),1,n,cost,initial)[0]
    practice_set=practice(seed(key,"assign"),size,k,book,mode)
    y=practice_set.rate(x)
    responses=fx.run(x[None],y[None],teachers)[0]
    return School(responses,x,y,cost),book


def trial(key,k,donor,school,mode,cases=8,size=12):
    """Paired direct and recipient rewards. Same bank for every donor and control."""
    baseline=practice(seed(key,"direct"),cases*size,k,donor,mode)
    students=[]
    for i in range(cases):
        child=seed(key,"student",i)
        pupil,book=student(child,school,32,8,size,k,donor,mode)
        independent=practice(seed(child,"followup"),size,k,book,mode)
        students.append((pupil,independent))

    def score(masks):
        direct=baseline.rate(masks)
        transfer=np.mean([s.rate(a.revise(masks)) for a,s in students],axis=0)
        return dict(direct=direct,edit=transfer)

    return score
