"""A portable rule for building a small compiler from scratch."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import rewrite as r, workshop as w
from .domain import seed

SOURCE=("ab","cd","abc")
TARGET=("ac","ad","abd")
SLOTS=16
ROUNDS=6
WIDTH=9
CUES="ABCDEFGHIJKLMNOP"
START=np.array([4,0,0,-1]+[0]*12,float)
FIXED=("usage","short","kb","yield","gain","trial","breadth","flat")


def features(g,item):
    u,v=item
    m=len(g)
    pos=[x//m for x in u]
    left=set(u)
    right=set(v)
    return (len(u)-len(v),len(u)>len(v),len(u),max(pos)+2,
            len(left),len(set(x%m for x in u)),len(left&right),
            sum(i==j for i,j in zip(u,v)),
            sum(a==b for a,b in zip(pos,pos[1:])),
            sum(a>b for a,b in zip(pos,pos[1:])),
            sum(abs(b-a) for a,b in zip(pos,pos[1:])),
            sum(a>b for a,b in zip(u,v)),u[0]==u[-1])


def view(g,pool,hits):
    # Natural units. Bound each structural cue so a count of twenty
    # matches is informative even on gate sets with thousands of options.
    structural=np.array([features(g,o) for o in pool.options],float)
    structural/=np.array([2,1,2,1,2,1,2,2,2,2,3,2,1])
    x=np.column_stack((np.log1p(hits),structural,np.log(pool.multiplicity),pool.origins))
    return x-x.mean(axis=0)


def select(score,k,ties):
    if len(score)<k or not np.isfinite(score).all():
        raise ArithmeticError("short or invalid menu")
    return tuple(sorted(np.lexsort((ties,-score))[:k].tolist()))


@dataclass
class Book:
    bank: tuple
    pool: w.Pool
    x: np.ndarray
    uses: np.ndarray
    value: np.ndarray | None
    replays: int
    ties: np.ndarray

    def slate(self,writer):
        if not isinstance(writer,str):
            return select(self.x@writer,SLOTS,self.ties)
        lhs=np.array([len(u) for u,v in self.pool.options])
        gain=np.array([len(u)-len(v) for u,v in self.pool.options])
        if writer=="kb":
            if len(gain)<SLOTS:
                raise ArithmeticError("short KB menu")
            return tuple(sorted(np.lexsort((self.ties,-np.array(self.pool.multiplicity),
                                             self.x[:,4],self.pool.origins))[:SLOTS].tolist()))
        if writer=="trial" and self.value is None:
            raise ValueError("missing single trials")
        score={"usage":self.uses,"short":-lhs,"gain":gain,"yield":self.uses*(gain+.5),
               "trial":self.value,"breadth":-lhs+.4*self.uses,"flat":np.zeros_like(gain)}[writer]
        return select(score,SLOTS,self.ties)

    def apply(self,g,slate):
        if len(set(slate))!=SLOTS or len(slate)!=SLOTS:
            raise ValueError("expected full slate")
        return w.install(g,self.bank,tuple(self.pool.options[i] for i in slate))


def opening(g,key,j,bank,*,frozen=False,replay=False):
    first=r.initial(g,WIDTH)
    if bank==first:
        pool=w.start(g,WIDTH)
    else:
        pool=w.complete(g,bank,parents=first if frozen else None)[0]
    census=w.programs(("observe",key,j),g,7,72,96)
    _,h,value,work=r.profile(g,bank,census,pool.options,replay)
    uses=h[len(bank):]
    ties=np.random.default_rng(seed("compiler-ties",key,j,g)).random(len(uses))
    return Book(bank,pool,view(g,pool,uses),uses,value if replay else None,work,ties)


def lengths(g,bank,words,check=False,n=WIDTH):
    out,_=r.reduce(g,bank,words)
    if check:
        for u,v in zip(words,out):
            if r.matrix(u,n,g)!=r.matrix(v,n,g):
                raise ArithmeticError("failed replay")
    return np.array(list(map(len,out)))


@lru_cache(16)
def full(g,n):
    return tuple(dict(r.initial(g,n)+r.basis(g,4)[0]).items())


def greedy(g,key,bank,writer,j,**kw):
    book=opening(g,key,j,bank,replay=isinstance(writer,str) and writer=="trial",**kw)
    picked=book.slate(writer)
    new,dropped=book.apply(g,picked)
    initial={u for u,v in w.start(g,WIDTH).options}
    fresh=sum(book.pool.options[i][0] not in initial for i in picked)
    return new,dict(overlaps=book.pool.pairs,proofs=len(book.pool.options),extra=book.replays,
                    new=fresh,dropped=dropped,size=len(new))
