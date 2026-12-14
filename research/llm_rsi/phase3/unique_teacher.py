"""Teachers propose SQL experiments. A separate student receives the actual rows and answers."""

from dataclasses import dataclass
from math import comb

import numpy as np

from . import unique as u,unique_law as law,unique_screen as screen

SIZES=(4,5,6)
WEIGHTS=(.25,.5,.25)


@dataclass(frozen=True)
class Book:
    terms: tuple
    matrix: np.ndarray

    @classmethod
    def read(cls,name):
        entries=screen.load(name)
        terms=screen.columns(screen.load("source")+screen.load("recipient"))
        base=u.rule(len(terms),B=1)
        deltas=[screen.compile_rule(p,terms)/10-base for p in entries]
        return cls(terms,np.array([base,*deltas]))

    @property
    def start(self):
        return self.matrix[0]

    def combine(self,w):
        return w@self.matrix

    def source_rule(self,program):
        return screen.compile_rule(screen.load()[program],self.terms)

    def signals(self,raw):
        pairs=u.terms(self.terms)
        crossed=raw[...,pairs[:,0]]*raw[...,pairs[:,1]]
        return np.concatenate((raw,crossed),axis=-1)@self.matrix.T


@dataclass(frozen=True)
class Cases:
    n: int
    t: int
    truth: np.ndarray
    noise: np.ndarray

    def rollout(self,book,w,edits=None):
        first=book.start if edits is not None else w
        return u.run(self.n,self.truth,self.noise,self.t,first,w,book.terms,edits)


def cases(key,b,n=10,t=20):
    rng=np.random.default_rng(u.seed("migration",key))
    count=rng.choice(SIZES,b,p=WEIGHTS)
    scores=rng.random((b,len(u.pairs(n))))
    order=scores.argsort(axis=1)[:,:max(SIZES)]
    truth=((np.uint64(1)<<order.astype(np.uint64))*(np.arange(order.shape[1])<count[:,None])).sum(1)
    return Cases(n,t,truth,u.tape(key,b))


def consistent(n,answers,records):
    """One common test set for every submitted schema in a question."""
    masks=u.masks(n)[records&((1<<n)-1)]
    labels=records>>n
    return np.array([(((a[:,None]&masks)!=0)==labels).all(1) for a in answers])


def grade(n,answers,records,mode,truth=None):
    if mode=="strong":
        if truth is None:
            raise ValueError("oracle needs public labels")
        return (answers==truth).astype(float)
    if truth is not None:
        raise ValueError("unexpected labels")
    accept=consistent(n,answers,records)
    if mode=="union":
        return accept.astype(float)
    if mode!="posterior":
        raise ValueError("unknown supervision")
    prior=np.zeros(len(u.pairs(n))+1)
    for k,w in zip(SIZES,WEIGHTS):
        prior[k]=w/comb(len(u.pairs(n)),k)
    mass=accept*prior[np.bitwise_count(answers)]
    for i in np.flatnonzero(mass.max(axis=0)>0):
        free,clauses=law.cells(n,records[i])
        mass[:,i]/=sum(prior[k]*law.hits(free,k,clauses) for k in SIZES)
    return mass


def compare(pack,traces,mode):
    a=np.stack([tr.answer for tr in traces])
    records=np.concatenate([tr.probes for tr in traces],axis=1)
    y=grade(pack.n,a,records,mode,pack.truth if mode=="strong" else None)
    return y,dict(calls=sum(int(tr.calls.sum()) for tr in traces),
                  rows=len(pack.truth),scores=y.mean(1).tolist(),digest=screen.digest(records,a,y))


def lessons(key,pack,book,w,mode):
    """The teacher controls only the suffix after a common experimental choice."""
    b=len(pack.truth)
    rng=np.random.default_rng(u.seed("paired",key))
    cuts=rng.integers(0,pack.t,size=b)
    first=pack.rollout(book,w,np.column_stack([cuts,np.full(b,-1)]))
    i=np.arange(b)
    j=first.chosen
    signals=book.signals(first.features)
    program=rng.integers(1,len(book.matrix),size=b)
    score=signals[:,:,0]+signals[i,:,program]
    score[first.offers==first.offers[i,j,None]]=-np.inf
    second=np.where(np.isfinite(score).any(1),score.argmax(1),j)
    other=pack.rollout(book,w,np.column_stack([cuts,second]))
    if (not np.array_equal(first.offers,other.offers) or
            not np.array_equal(first.features,other.features) or
            not np.array_equal(other.chosen,second) or
            ((first.probes!=other.probes)&(np.arange(pack.t)<cuts[:,None])).any()):
        raise ArithmeticError("fork changed prefix")
    delta=signals[i,second]-signals[i,j]
    r,stats=compare(pack,[first,other],mode)
    y=r[1]-r[0]
    return delta,y,dict(stats,nonzero=int(np.count_nonzero(y)),different=int((second!=j).sum()),
                        contrast=screen.digest(cuts,first.offers,second,delta))


def fit(archive,shrink):
    """Ridge on paired improvements, shrinking toward zero."""
    x=np.concatenate([rows for rows,_ in archive])
    y=np.concatenate([values for _,values in archive])
    a=x.T@x+shrink*np.eye(x.shape[1])
    return np.linalg.solve(a,x.T@y)


def candidates(book,current,archive):
    # Express an edit in units of the incumbent's Balance coefficient.
    recent=book.combine(fit(archive[-1:],100.))
    replay=book.combine(fit(archive,50.*len(archive)))
    ordered=[current+recent,current+4*recent,
             book.start+2*replay,book.start+6*replay]
    result=[]
    for row in ordered:
        policy=row.copy()
        policy[0]=max(.5,policy[0])
        policy/=policy[0]
        policy[1:]/=max(1.,np.linalg.norm(policy[1:]))
        result.append(policy)
    return [current,*result]


def jury(key,b,book,options,mode):
    panel=cases(key,b)
    trials=[panel.rollout(book,w) for w in options]
    y,stats=compare(panel,trials,mode)
    win=int(y.sum(1).argmax())
    return options[win],dict(stats,chosen=win)
