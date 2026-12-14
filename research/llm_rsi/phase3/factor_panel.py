"""Fresh public budget test. Retain every per-job attempt count and resource log."""

from hashlib import sha256
from math import comb
from time import perf_counter

import numpy as np

from . import factors as f, factor_search as s

WIDTHS = (12,16,20,24,28,32)
ATTEMPTS = 16
DIFFICULTY = 1.25
GREEDY = ("both", "scarce", "average")


def panel(key, count, widths=WIDTHS, density=DIFFICULTY):
    for n in widths:
        for i in range(count):
            yield f.sample(n,density,[key,i]), [key,n,i]


def reference(job, key):
    groups = [s.run(job,48*s.local(name),32,[key,name]) for name in GREEDY]
    best = min(groups, key=lambda g:g.sizes.min())
    i = best.sizes.argmin()
    cover = best.words[i,:best.sizes[i]].tolist()
    budget = len(cover)+len(job.rows)
    if not f.verify(job,f.emit(job,cover),budget):
        raise ArithmeticError("infeasible reference")
    return cover


def generate(key, count=32, **kwargs):
    return [reference(j,k) for j,k in panel(key,count,**kwargs)]


def rates(values):
    best=[]
    best_at=[]
    for k in (1,4,16):
        per=[1-np.mean([comb(ATTEMPTS-int(row),k) for row in hits])/comb(ATTEMPTS,k)
             for hits in values.values()]
        best.append(per)
        best_at.append(max((int(n) for n,p in zip(values,per) if p>=.5),default=0))
    return dict(star=best_at,by_width=np.asarray(best).T.tolist(),
                mean=np.mean(best,axis=1).tolist())


def evaluate(table, key, size, refs, *, runner=s.run, **kwargs):
    start=perf_counter()
    hits, lengths = {}, {}
    stats=np.zeros(3)
    steps, work, nvalid, over = 0, 0, 0, []
    fingerprint=sha256()
    for (j,k), ref in zip(panel(key,size,**kwargs),refs,strict=True):
        solutions=runner(j,table,ATTEMPTS,[k,"eval"])
        stats+=solutions.info.sum(0)
        solutions.replay(j)
        pass_mask=solutions.sizes<=len(ref)
        nvalid+=int(pass_mask.sum())
        over.append(float(solutions.sizes.mean()-len(ref)))
        hits.setdefault(j.n,[]).append(int(pass_mask.sum()))
        lengths.setdefault(j.n,[]).append(solutions.sizes.tolist())
        steps+=int(solutions.info[:,0].sum())
        work+=int(solutions.info[:,1].sum())
        fingerprint.update(solutions.words.tobytes())
    optional={} if runner is s.run else dict(counters=stats.tolist())
    return dict(**optional,**rates(hits),hits=hits,sizes=lengths,replayed=len(over)*ATTEMPTS,accepted=nvalid,
                excess=float(np.mean(over)),steps=steps,candidates=work,
                sha256=fingerprint.hexdigest(),seconds=perf_counter()-start)
