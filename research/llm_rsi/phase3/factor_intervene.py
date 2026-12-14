"""Train an audit rule using the errors its proposed interventions expose."""

import numpy as np

from . import factor_repair as rp, factor_bp as bp


def locate(t,cover,key):
    """46E prefix search over non-peeling decisions. A tie is not a loss."""
    a=t.word
    lo,hi=0,len(t.free)
    work=np.zeros(4,np.int64)
    cost=len(cover)
    if cost>=len(a):
        return -1,work
    if not hi:
        raise ArithmeticError("lost after peeling only")
    # At any prefix, use the cheaper of one new completion and
    # the challenger stripped of choices that are no longer needed.
    pos=np.full(t.n**2,len(cover),np.int32)
    pos[cover]=np.arange(len(cover))
    owner=pos[t.rows].min(1)
    while hi-lo>1:
        j=(lo+hi)//2
        i=t.free[j]
        trial=t.revise(i,[key,"locate",int(i)],ban=False)
        if not t.check(trial.word):
            raise ArithmeticError("bad suffix")
        work+=trial.work
        size=min(i+len(np.unique(owner[t.covered>=i])),len(trial.word))
        if size>cost:
            hi=j
        else:
            lo=j
            cost=size
    return lo,work


def signals(t):
    # For each pair inspect the rows it alone pays for at the end.
    # How much reuse would each alternative unlock among those rows?
    x=t.features()
    order=np.full(t.n**2,len(t.word),np.int32)
    order[t.word]=np.arange(len(t.word))
    a=order[t.rows]
    private=(a<len(t.word)).sum(1)==1
    original=t.rows[private]
    owner=a[private].min(1)
    alt=original[order[original]==len(t.word)].reshape(-1,2)
    others=np.bincount(alt.ravel(),minlength=len(order))[alt]
    maximum=others.max(1)
    alternative=1./maximum
    lo=np.zeros(len(t.word))
    np.maximum.at(lo,owner,maximum)
    value=np.bincount(owner,alternative,minlength=len(t.word))
    # A replacement for a pair whose private rows would be cheap to
    # cover collectively may make the solution shorter.
    return np.column_stack([x,lo[t.free],value[t.free],value[t.free]/x[:,2],
                            value[t.free]/np.maximum(1.,x[:,11])])


def make(job,key,tries=8):
    t=rp.Trace(job,key)
    if not t.check(t.word):
        raise ArithmeticError("base program")
    batch=bp.run(job,t.policy,tries,[key,"pool"])
    batch.replay(job)
    k=batch.sizes.argmin()
    cover=batch.words[k,:batch.sizes[k]]
    h,w=locate(t,cover,key)
    return t,h,w,batch


def change(t,k,j,*,ban=True):
    i=t.free[j]
    result=t.revise(i,[k,"query",int(i)],ban=ban)
    if not t.check(result.word):
        raise ArithmeticError("invalid repair")
    return result
