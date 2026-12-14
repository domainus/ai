"""One-row counterfactual advice. Only the three continuation lengths cross to a lesson."""

from dataclasses import dataclass

import numpy as np

from . import factors as f, factor_search as s, factor_exact as x
from .domain import seed


@dataclass
class Case:
    job: f.Job
    options: np.ndarray
    first: np.ndarray
    values: np.ndarray
    residuals: list
    key: object


def neighborhood(job, options, first):
    """For each candidate, count every incident local Qwen context."""
    deg=np.bincount(options.ravel(),minlength=job.n**2).clip(0,s.CAP)
    hits=deg[options]
    out=np.zeros((len(first),s.DIM),np.int32)
    for i,p in enumerate(first):
        mask=options==p
        other=hits[mask.any(1)][~mask[mask.any(1)]].reshape(-1,2)
        np.add.at(out[i], s.IDS[deg[p],other[:,0],other[:,1]],1)
    return out


def prepare(job,row,key):
    a=job.options
    top=a[row]
    vals=neighborhood(job,a,top)
    left=[]
    for p in top:
        rows=tuple(r for r,keep in zip(job.rows,(a!=p).all(1),strict=True) if keep)
        left.append(f.Job(job.n,rows) if rows else None)
    return Case(job,a,top,vals,left,key)


def cases(key,size,widths=(8,9,10),density=1.2):
    rng=np.random.default_rng(seed("fork",key))
    for i in range(size):
        k=[key,i]
        job=f.sample(int(rng.choice(widths)),density,k)
        yield prepare(job,int(rng.integers(len(job.rows))),k)


def exact(cases):
    out=[]
    nodes=0
    for t in cases:
        costs,_,work=x.solve(t.job,t.first)
        nodes+=int(work.sum())
        out.append(costs)
    return np.array(out),nodes


def proposals(tasks,table,count=4,paired=True,runner=s.run):
    out=[]
    work=np.zeros(3)
    for t in tasks:
        costs=np.ones((count,3),np.int32)
        for j,job in enumerate(t.residuals):
            if job is None:
                continue
            key=[t.key, "shared" if paired else j]
            batch=runner(job,table,count,key)
            batch.replay(job)
            costs[:,j]+=batch.sizes
            work+=batch.info.sum(0)
        out.append(costs)
    return np.array(out),work.astype(int).tolist()


def tied(x,truth):
    """Uniform credit at the minimum, including cases with several best actions."""
    p=x==x.min(-1,keepdims=True)
    return (p*truth).sum(-1)/p.sum(-1)


def loss(course,exact):
    truth=exact-exact.min(1,keepdims=True)
    eligible=truth.any(1)
    gap=course-exact
    if (gap<0).any() or truth.max()>1:
        raise ArithmeticError("inconsistent completion")
    use=tied(course,truth)
    optimum=tied(course,gap)
    # Act on the set of cheapest continuations. Distinguish all tied costs
    # from a genuine error in identifying the set of optimal actions.
    mask=course==course.min(1,keepdims=True)
    oracle=truth==0
    return dict(error=float(use.mean()),extra=float(gap.mean()),
                conditional=float(use[eligible].mean()) if eligible.any() else None,
                mismatch=int((oracle!=mask).any(1).sum()),
                all_bad=int((~(mask&oracle)).all(1).sum()),
                selected=float(optimum.mean()),decisive=int(eligible.sum()))
