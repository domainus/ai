"""Fixed exchange rules and matched whole-slate verification at 96 slots."""

from dataclasses import dataclass

import numpy as np

from . import forge as f, toggle as t
from .domain import seed

SIZE=160
SLOTS=f.SLOTS*f.ROUNDS
# At most twelve disjoint exchanges per proposal.
MOVES=(1,4,8,12)


@dataclass
class Site:
    starter:tuple
    candidates:tuple
    count:np.ndarray
    ties:np.ndarray

    @property
    def start(self):
        return np.arange(SIZE)<SLOTS

    def bank(self,mask):
        if mask.shape!=(SIZE,) or mask.dtype!=np.bool_ or mask.sum()!=SLOTS:
            raise ValueError("expected a full bank")
        return self.starter+tuple(self.candidates[j] for j in np.flatnonzero(mask))


def site(g,key):
    starter=f.r.initial(g,f.WIDTH)
    candidates=f.full(g,f.WIDTH)[len(starter):]
    noise=np.random.default_rng(seed("exchange-ties",key,g)).random(len(candidates))
    words=f.w.programs(("menu",key),g,7,72,576)
    _,h,_,_=f.r.profile(g,starter,words,candidates)
    freq=h[len(starter):]
    ids=np.lexsort((noise,-freq))[:SIZE]
    return Site(starter,tuple(candidates[j] for j in ids),freq[ids],noise[ids])


def sample(g,key,j):
    def group(tag,size):
        return [u for walk in (False,True) for u in
                f.w.programs((tag,key,j),g,9,160,size,walk)]
    return group("response",64),group("approval",64)


def expand(e,origin,mask):
    """Transport the same degree-two approximation to a different incumbent."""
    x=np.logical_xor(origin,mask)
    sign=1-2*x.astype(int)
    return (e.one+e.two@x)*sign,e.two*sign[:,None]*sign


def path(mask,d,M,ties):
    """Greedy disjoint exchanges in the quadratic surrogate."""
    new=mask.copy()
    blocked=np.zeros(len(mask),bool)
    credit=d.astype(float)+ties*1e-5*(1-2*mask.astype(int))
    for j in range(max(MOVES)):
        add=np.flatnonzero(~mask & ~blocked)
        drop=np.flatnonzero(mask & ~blocked)
        gains=credit[add,None]+credit[drop]+M[np.ix_(add,drop)]
        a,b=divmod(int(gains.argmax()),len(drop))
        i,k=add[a],drop[b]
        blocked[[i,k]]=True
        new[[i,k]]=True,False
        credit+=M[i]+M[k]
        if j+1 in MOVES:
            yield new.copy()


def ballot(bank,mask,one,two,kind):
    yield mask
    prior=bank.count*(1-2*mask.astype(int))
    pairs=[(w,a) for w in (0.,.25,1.) for a in (0.,.5)]
    if kind=="linear":
        pairs=[(0.,a) for a in (0.,.125,.25,.5,1.,2.)]
    for weight,anchor in pairs:
        yield from path(mask,one+anchor*prior,two*weight,bank.ties)


def vote(g,site,masks,jury):
    """Same ballots, including duplicates. An exact tie retains the incumbent."""
    lengths=t.ballots(g,site.starter,site.candidates,masks,jury)
    results=lengths.sum(1)
    winner=int(results.argmin())
    return masks[winner],dict(slot=winner,delta=int(results[0]-results[winner]),
                              distinct=len({u.tobytes() for u in masks}))


def solve(g,bank,panels,kind):
    """Accumulate a common number of local tables per arm."""
    if kind not in ("linear","start","current","pool"):
        raise ValueError(kind)
    here=bank.start
    history=[here]
    observations=[]
    logs=[]
    jury=[]
    for fit,extra in panels:
        jury+=extra
        origin=bank.start if kind=="start" else here
        effects=t.measure(g,bank.starter,bank.candidates,origin,fit)
        observations.append((effects,origin))
        # The final mask of each visit is immutable. Combine locally translated
        # marginal gains before shrinking the interactions of a bundle.
        use=observations[-1:] if kind=="current" else observations
        pairs=[expand(e,w,here) for e,w in use]
        one,two=(np.mean(col,axis=0) for col in zip(*pairs))
        if kind=="linear":
            # No use of pairs, including in the transport of old responses.
            one=np.mean([e.one*np.where(w==here,1,-1) for e,w in use],axis=0)
        choices=list(ballot(bank,here,one,two,kind))
        final,log=vote(g,bank,choices,jury)
        logs.append(dict(**log,work=effects.work.tolist(),moved=int((here!=final).sum()//2)))
        here=final
        history.append(here)
    return history,logs
