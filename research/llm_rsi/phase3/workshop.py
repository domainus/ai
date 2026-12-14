"""Construct competing compiler changes using exact, public equalities."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import rewrite as r
from .domain import seed


def programs(key,g,n,length,batch,walk=False):
    rng=np.random.default_rng(seed("workshop",key,g,n,length,batch,walk))
    m=r.alphabet(g)
    if not walk:
        return list(map(bytes,rng.integers((n-1)*m,size=(batch,length),dtype=np.uint8)))
    x=rng.integers(n-1,size=batch)
    words=np.empty((batch,length),np.uint8)
    for i in range(length):
        x=(x+rng.integers(-1,2,batch)).clip(0,n-2)
        words[:,i]=x*m+rng.integers(m,size=batch)
    return list(map(bytes,words))


def compact(g,rules):
    """The first matching proper factor makes an entire left side unreachable."""
    lhs,rhs=zip(*rules)
    proper,_=r.reduce(g,rules,[a for u in lhs for a in (u[:-1],u[1:])])
    shadow=[x!=u[:-1] or y!=u[1:] for u,x,y in zip(lhs,proper[::2],proper[1::2])]
    new,_=r.reduce(g,rules,rhs)
    reduced=tuple((u,v) for u,v,skip in zip(lhs,new,shadow) if not skip)
    # Deleting a shadowed rule cannot change a trace. Simplifying a right
    # side may change a trace in context, so keep the original equation
    # as an inclusion question whenever its left side was removed.
    inclusions=tuple((u,v) for (u,v),skip in zip(rules,shadow) if skip)
    return reduced,inclusions


@dataclass(frozen=True)
class Pool:
    options: tuple
    multiplicity: tuple
    origins: tuple
    raw: int
    pairs: int
    novel: int


def complete(g,bank,n=5,limit=8,*,parents=None,exclude=()):
    """All directed conclusions. Prefer smaller RHS, then shorter source proof."""
    origins={}
    p=r.conflicts(g,bank if parents is None else parents,n,limit,origins=origins)
    q=[pair for pair in p if pair not in exclude]
    lookup={}
    repeats=Counter()
    born={}
    for pair,item in zip(q,r.finish(g,bank,q)):
        if not item:
            continue
        u,v=item
        if u not in lookup or r.order(v)<r.order(lookup[u]):
            lookup[u]=v
        repeats[item]+=p[pair]
        born[item]=min(born.get(item,limit),origins[pair])
    if lookup.keys()&dict(bank).keys():
        raise ArithmeticError("admitted an existing left side")
    options=tuple(sorted(lookup.items()))
    pool=Pool(options,tuple(repeats[a] for a in options),tuple(born[a] for a in options),
              sum(p.values()),len(p),len(q))
    return pool,q


@lru_cache(16)
def start(g,n,limit=8):
    return complete(g,r.initial(g,n),5,limit)[0]


def install(g,bank,changes):
    """Discharge inclusions before generating new overlaps. Never grow past the slots."""
    a=bank+tuple(changes)
    dropped=0
    while True:
        a,inc=compact(g,a)
        if not inc:
            return a,dropped
        dropped+=len(inc)
        # The erased left sides all decrease on a proper subword, so
        # every replacement is strictly below the equation it discharges.
        fresh=set(r.finish(g,a,inc))-{None}
        extra=dict(sorted(fresh,key=lambda rule:r.order(rule[1]),reverse=True))
        a+=tuple(sorted(extra.items()))


def prune(g,limit):
    # For comparison with 43A. Check a raw pair once, even if the
    # deterministic normal forms of its two sides later change.
    a=r.initial(g,4)
    known=dict(r.basis(g,4)[0])
    seen=set()
    rows=[]
    for j in range(12):
        pool,q=complete(g,a,4,limit,exclude=seen)
        seen.update(q)
        a,count=install(g,a,pool.options)
        rows.append(dict(visits=j+1,added=len(pool.options),questions=pool.novel,
                         inclusions=count,total=len(a),
                         necessary=len(dict(a).keys()&known.keys())-len(r.initial(g,4))))
        if not pool.options:
            return rows
    raise ArithmeticError("unfinished census")
