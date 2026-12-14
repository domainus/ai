"""39B. Public whole migrations and a separate confidence audit after training."""

from math import comb
from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from . import glossary as t

q,s = t.q,t.s
r = s.r
N_CAL = 64


def panel(vectors, key, count, fold, draws):
    panels = []
    for n in q.RUNGS:
        data,y = r.school(key,[fold],n,count)
        rng = np.random.default_rng(s.task.seed("gloss-test",key,n))
        noise = rng.gumbel(scale=.01,size=(2,count,draws,n,n))
        base = r.scores(np.eye(vectors.shape[1]),data,vectors)
        panels.append(SimpleNamespace(data=data,y=y,noise=noise,scale=tuple(map(q.d.norm,base))))
    return panels


def normalized(x, kernel):
    return x/np.maximum(.1,(x@kernel*x).sum(1,keepdims=True))**.5


def scores(inputs, model, item):
    x,z = inputs
    wt = r.scores(model.terms,item.data,z)
    ct = r.scores(model.context,item.data,x)
    pair = []
    for w,c,size in zip(wt,ct,item.scale,strict=True):
        raw = w+.5*c
        norm = q.d.norm(raw)
        if not np.all(norm>0):
            raise ArithmeticError("zero assignment scale")
        pair.append(raw*(size/norm))
    return pair


def quality(score, chosen):
    """Smallest two-way exchange cost on the unperturbed scores."""
    columns = np.take_along_axis(score[:,None],chosen[...,None,:],axis=-1)
    diagonal = np.diagonal(columns,axis1=-2,axis2=-1)
    change = diagonal[...,None]-columns
    cost = change+change.swapaxes(-1,-2)
    j = np.arange(score.shape[-1])
    cost[...,j,j] = np.inf
    return cost.min((-2,-1))


def decode(pair, noise):
    picks, margins = [], []
    for scores0, perturbation in zip(pair,noise,strict=True):
        chosen = r.task.decode(scores0[:,None]+perturbation)
        picks.append(chosen)
        margins.append(quality(scores0,chosen))
    z = np.minimum(*margins)
    n = pair[0].shape[-1]
    features = np.stack([np.ones_like(z), np.full_like(z,np.log(n/12)),np.arcsinh(z/.05)],-1)
    return picks,features


def correct(picks,truth):
    left,right = picks
    return (left==np.take_along_axis(right,truth[:,None],axis=-1)).all(-1)


def calibrate(cases, models, context):
    """Fit after all snapshots are frozen. The coach never sees these labels."""
    xx,yy = [],[]
    for item in cases:
        pair = scores(context,models,item)
        picks, features = decode(pair,item.noise)
        xx.append(features[:,0])
        yy.append(correct(picks,item.y)[:,0])
    x,y = np.concatenate(xx),np.concatenate(yy)
    w = np.zeros(x.shape[1])
    for _ in range(20):
        p = expit(x@w)
        h = (x.T*(p*(1-p)))@x + np.eye(len(w))
        step = np.linalg.solve(h,x.T@(y-p)-w)
        w += step
        if np.linalg.norm(step)<1.e-8:
            return w
    raise ArithmeticError("calibration fit")


def rates(ok, accept):
    n = ok.shape[1]
    misses = n-ok.sum(1)
    hit = [1-sum(comb(int(i),k) for i in misses)/(len(ok)*comb(n,k)) for k in (1,4,16)]
    return dict(hit=hit,gap=float(accept.mean()-ok.mean()),false=float((accept & ~ok).mean()))


def summarize(rows):
    agg = {name:np.mean([row[name] for row in rows],0).tolist()
           for name in ("hit","gap","false","greedy","forecast_gap","raw_gap")}
    agg["max_gap"] = max(abs(row["gap"]) for row in rows)
    agg["d"] = max([0]+[n for n,row in zip(q.RUNGS,rows,strict=True) if row["hit"][0]>=.5])
    return dict(rows=rows,**agg)


def test(model, inputs, cases, calibration, extra=False):
    x = normalized(inputs[0],model.context)
    z = normalized(inputs[1],model.terms)
    w = calibrate(calibration,model,(x,z))
    rows = []
    for item in cases:
        pair = scores((x,z),model,item)
        count = q.SAMPLES*(4 if extra else 1)
        picks,f = decode(pair,item.noise[:,:,:count])
        # Finalize predictions before the scoring function receives the answer.
        prob = expit(f@w)
        accept = prob>=.5
        agree = np.logical_and(*[(y==m.argmax(-1)[:,None]).all(-1)
                                 for y,m in zip(picks,pair,strict=True)])
        out = r.join(*pair)
        ok = correct(picks,item.y)
        stats = rates(ok,accept)
        if extra:
            # Treat a block of 4 as a logical try and count all 64 physical tries.
            miss = 64-ok.sum(1)
            stats["hit"] = [1-sum(comb(int(j),k) for j in miss)/(len(ok)*comb(64,k))
                            for k in (4,16,64)]
        rows.append(dict(**stats,ok=q.pack(ok),accept=q.pack(accept),
                         forecast_gap=float(prob.mean()-ok.mean()),
                         raw_gap=float(agree.mean()-ok.mean()),
                         greedy=float((out==item.y).all(-1).mean())))
    return dict(**summarize(rows),calibration=w.tolist())
