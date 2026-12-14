"""Train a compiler on losses witnessed by exchanges with another legal program."""

import numpy as np

from .domain import seed
from . import factors as f, factor_search as s, factor_merge as m


def lessons(job, a, losses):
    """One negative and a set of legal replacements at the incident prefix."""
    if not losses:
        return
    rows = job.options
    index = np.full(job.n**2,len(a))
    index[list(a)] = np.arange(len(a))
    served = index[rows].min(1)
    for loss in losses:
        opts = rows[served>=loss.index]
        count = np.bincount(opts.ravel(),minlength=job.n**2)
        if ((count[opts]==1).sum(1)>=2).any():
            continue  # the policy cannot change a forced step
        d = np.minimum(s.CAP,count[opts])
        ix = s.IDS[d,np.roll(d,-1,axis=1),np.roll(d,1,axis=1)]
        pairs, id = np.unique(opts.ravel(),return_inverse=True)
        cues = np.zeros((len(pairs),s.DIM))
        np.add.at(cues,(id,ix.ravel()),1)
        ours = np.searchsorted(pairs,a[loss.index])
        choices = np.searchsorted(pairs,sorted(loss.add))
        if not np.array_equal(pairs[choices],sorted(loss.add)):
            raise ArithmeticError("reply already covered")
        yield cues, ours, choices


def soft(s):
    u = np.exp(s-s.max())
    return u/u.sum()


def signal(table, cues, ours, choices, how):
    z = cues@table
    if how=="avoid" or not len(choices):
        return cues[ours]-soft(z)@cues
    if how=="replace":
        return cues[ours]-soft(z[choices])@cues[choices]
    if how=="copy":
        return soft(z)@cues-soft(z[choices])@cues[choices]
    raise ValueError(how)


def choose(job, a, merge, how, key):
    if not merge.losses:
        return
    if how not in ("random","early","late","rejected"):
        yield from lessons(job,a,merge.losses)
        return
    # Same number of mistakes, attributed elsewhere on the same trajectory.
    slots = [m.Exchange(i,frozenset(),frozenset(),())
             for i,p in enumerate(a) if p in merge.edges]
    pool = list(lessons(job,a,slots))
    n = len(merge.losses)
    if len(pool)<n:
        raise ArithmeticError("loss on forced action")
    if how=="random":
        rng = np.random.default_rng(seed("credit",key))
        yield from (pool[i] for i in rng.choice(len(pool),n,replace=False))
    elif how=="early":
        yield from pool[:n]
    elif how=="late":
        yield from pool[-n:]
    else:
        yield from pool


def teach(jobs, table, key, how, count=8, rival="best"):
    if (count<2 or rival not in ("next","best") or rival=="next" and count%2 or
            how not in ("avoid","replace","copy","random","early","late","rejected")):
        raise ValueError("exchange policy")
    diff = np.zeros((len(jobs),s.DIM))
    totals = np.zeros(6,dtype=np.int64)
    for i,job in enumerate(jobs):
        batch = s.run(job,table,count,[key,i])
        batch.replay(job)
        paths = [w[:n].tolist() for w,n in zip(batch.words,batch.sizes,strict=True)]
        rows = job.options.tolist()
        best = int(batch.sizes.argmin())
        totals[:3] += batch.sizes.sum(),int(batch.info[:,0].sum()),int(batch.info[:,1].sum())
        for j,a in enumerate(paths):
            k = (j^1) if rival=="next" else best
            if k==j:
                continue
            merge = m.combine(rows,a,paths[k])
            program = f.emit(job,merge.cover)
            if not f.verify(job,program,len(rows)+len(merge.cover)):
                raise ArithmeticError("invalid exchange")
            totals[3] += len(merge.losses)
            totals[4] += min(len(a),len(paths[k]))-len(merge.cover)
            for event in choose(job,a,merge,how,[key,i,j]):
                diff[i] += signal(table,*event,how)
                totals[5] += 1
    return diff/count, dict(zip(("size","steps","work","losses","saved","signals"),
                                totals.tolist(),strict=True))
