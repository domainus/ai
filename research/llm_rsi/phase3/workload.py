"""A reusable SQL fixture library under a finite number of calibration requests."""

from contextlib import closing
from dataclasses import dataclass

import numpy as np

from . import reporting as r, reporting_bound as prior
from .domain import seed

CAP = 12


@dataclass(frozen=True)
class Deck:
    # Rows correspond to streams. Clusters of tied weights are broken at construction.
    document: tuple
    tests: np.ndarray
    mass: np.ndarray
    conditions: np.ndarray
    counts: np.ndarray
    hit: np.ndarray


def deck(doc):
    pool,masks = prior.possible(doc)
    prob = masks.sum(1)
    left = prob.copy()
    first = np.full(len(left),-1,int)
    tests,mass = [],[]
    while left.sum():
        j = int(np.argmax(left@masks))
        win = masks[:,j] & (left!=0)
        first[win] = len(tests)
        tests.append(pool[j])
        mass.append(int(left[win].sum()))
        left[win] = 0
    if len(tests)>CAP or np.any(first<0):
        raise ValueError("local cover exceeds capacity")
    conditions = [(j,int(v)) for j in range(len(r.MEASURES)) if j not in dict(doc)
                  for v,count in zip(*np.unique(r.TABLE[pool,j],return_counts=True),strict=True)
                  if v!=-99 and 15*len(pool)<=100*count<=60*len(pool)]
    if not np.array_equal(masks,[r.TABLE[pool,j]==v for j,v in conditions]):
        raise ValueError("condition mapping")
    return Deck(doc,np.array(tests),np.array(mass),np.array(conditions),prob,first)


def bank(key,size,exclude=()):
    skip = set(exclude)
    docs = [s.exposed for s in r.clauses(key,size+len(skip)) if s.exposed not in skip]
    return [deck(d) for d in docs[:size]]


@dataclass(frozen=True)
class Batch:
    incidence: np.ndarray  # installation, template, stream
    stream: np.ndarray     # installation, stream -> index into bank
    chance: np.ndarray     # stream-indexed next-test probabilities, trailing ones
    hit: np.ndarray        # zero-indexed first successful probe, server only
    hidden: np.ndarray     # exact clause number, server only
    jitter: np.ndarray     # independent tie keys

    def subset(self,ix):
        return Batch(self.incidence[ix],self.stream[ix],self.chance[ix],
                     self.hit[ix],self.hidden[ix],self.jitter[ix])


def exercise(key,cards,batch,n,k,m,overlap=.7):
    """Workflow clusters. Each template samples k different streams without replacement."""
    rng = np.random.default_rng(seed("public-sql",key))
    if not (2<=k<=n and 0<=overlap<=1 and n<=len(cards)):
        raise ValueError("shape")
    ids = rng.random((batch,len(cards))).argsort(axis=1)[:,:n].copy()
    # Similar reports tend to use streams from the same neighborhood.
    shift = rng.integers(0,n,(batch,m,1))
    local = ((np.arange(n)-shift)%n < min(n,k+2))
    noise = rng.random((batch,m,n))
    scores = noise-overlap*local
    rank = scores.argsort(2).argsort(2)
    inc = (rank<k)
    prob = np.ones((len(cards),CAP+1))
    for j,c in enumerate(cards):
        prob[j,:len(c.mass)] = c.mass/np.cumsum(c.mass[::-1])[::-1]
    hidden,hit = np.empty_like(ids),np.empty_like(ids)
    for h,i in enumerate(ids.ravel()):
        c = cards[i]
        j = np.searchsorted(c.counts.cumsum(),rng.integers(c.counts.sum()),side="right")
        hidden.flat[h] = j
        hit.flat[h] = c.hit[j]
    return Batch(inc,ids,prob[ids],hit,hidden,rng.random((batch,n)))


def reveal(cards,panel,row,position):
    """Recover the actual SQLite condition and the proposed multiset."""
    for i,code,z in zip(panel.stream[row],panel.hidden[row],position,strict=True):
        card = cards[i]
        h,v = map(int,card.conditions[code])
        yield r.Spec(card.document,(h,v)),r.UNIVERSE[card.tests[z]]


def validate(cards,panel):
    """Check every local probe through the first hit plus the compound template."""
    with closing(r.connect()) as db:
        for i,inc in enumerate(panel.incidence):
            for pos in range(int(panel.hit[i].max())+1):
                ix = np.minimum(pos,panel.hit[i])
                specs,words = zip(*reveal(cards,panel,i,ix),strict=True)
                for j,(spec,word) in enumerate(zip(specs,words,strict=True)):
                    if r.accepted(db,(spec,),(word,)) != (pos>=panel.hit[i,j]):
                        raise ArithmeticError("local trace")
                a = inc[pos%len(inc)]
                ok = r.accepted(db,[s for s,t in zip(specs,a) if t],
                                [w for w,t in zip(words,a) if t])
                if ok!=bool((ix[a]==panel.hit[i,a]).all()):
                    raise ArithmeticError("report")
