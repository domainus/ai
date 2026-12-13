"""Public 35C. One measured history per disagreement, including all 65 charges."""

from dataclasses import asdict
from hashlib import sha256
import json
from math import log
from time import perf_counter

import numpy as np

from . import peel_fit as fit, breed_sql as sql
from .domain import HERE, seed
from .dispute_law import Mass, logistic

KEY,N,VISITS=9075,768,6
OUT=HERE/f"dispute-{KEY}.json"
# Initial log odds, multiplier and per-visit minimum exploration.
ARMS={"mild":(-.4,4,(0.,)*6),"cold":(-.4,32,(0.,)*6),"warm":(.4,32,(0.,)*6),
      "balanced":(-.4,32,(.5,)*6),"floor":(-.4,32,(.4,)*6),
      "pulse":(-.4,32,(.4,0.,0.,0.,0.,0.)),"split":(-.4,32,(.1,)*4+(0.,0.)),
      "small":(-.4,32,(.2,0.,0.,0.,0.,0.))}


def last(old,new,order,submit):
    """Signed loss on the final flip. Only scalar responses enter the scan."""
    if old.dtype!=bool or new.dtype!=bool or old.shape!=new.shape:
        raise ValueError("two binary solvers")
    i,j=np.nonzero(old!=new)
    n=old.shape[1]
    if order.shape!=old.shape or not (np.sort(order,axis=1)==np.arange(n)).all():
        raise ValueError("need an order")
    earlier=order[i]
    earlier=earlier[earlier!=j[:,None]].reshape(len(i),n-1)
    bits=sql.bits(n)
    focal=bits[j]
    start=sql.mask(old)[i]
    # Replay the two possible decisions together. Each column evolves separately.
    word=np.stack([start,start^focal],1)
    score=submit(i,word)
    for step in earlier.T:
        flip=bits[step,None]
        value=submit(i,word^flip)
        word^=flip*(value>score)
        score=np.maximum(value,score)
    return score-submit(i,word^focal[:,None])


def observations(bank,w0,w6,z6,mode):
    def submit(rows,word):
        err=(word^bank.policy[rows,None])[...,None]&bank.clients[rows,None,:]
        if mode=="strong":
            return 2*np.ldexp(1.,-np.bitwise_count(err).astype(np.int16)).sum(-1)
        if mode=="blind":
            return (err==0).sum(-1)
        raise ValueError("unknown label mode")
    return last(w0,w6,np.argsort(abs(z6),axis=1,kind="stable"),submit)


def update(value,choice):
    """Only one signed magnitude per dispute. The other history is unavailable."""
    new=np.where(choice,value>0,value<0)
    weights=np.sqrt(abs(value))
    pos=weights[new].sum()
    neg=weights[~new].sum()
    if min(pos,neg)<=0:
        raise ArithmeticError("missing class")
    return dict(mass=[float(pos),float(neg)],labeled=int((value!=0).sum()),x=log(pos/neg))


def action(x,k,f):
    return f+(1-2*f)*logistic(k*x)


def experiment(batches):
    states={name:[] for name in ARMS}
    for g,(scores,noise) in enumerate(batches):
        for name,(start,k,floors) in ARMS.items():
            history=states[name]
            q=action(history[-1]["x"] if g else start,k,floors[g])
            submitted=noise<q
            emitted=scores[np.arange(len(submitted)),submitted.astype(int)]
            info=update(emitted,submitted)
            history.append(dict(q=q,selected=int(submitted.sum()),**info))
    return states


def diagnose(scores,truth):
    """Done after learning. Truth and the unused scores never enter an update."""
    if scores.shape!=(len(truth),2) or truth.dtype!=bool:
        raise ValueError("dispute alignment")
    win=np.where(truth[:,None]==np.arange(2),scores,-scores)
    if (win<0).any():
        raise ArithmeticError("incorrect certificate")
    right=np.sqrt(np.abs(np.where(truth,scores[:,1],scores[:,0])))
    wrong=np.sqrt(np.abs(np.where(truth,scores[:,0],scores[:,1])))
    if (right<wrong).any():
        raise ArithmeticError("nonmonotone")
    return Mass(*[float((v*t).mean()) for t in (truth,~truth) for v in (right,wrong)])


def thresholds(m):
    result=dict(mass=asdict(m),balanced=logistic(m.logit(.5)),old=logistic(m.logit(0)),
                new=logistic(m.logit(1)))
    for name,fn in (("critical",m.critical),("floor",lambda:m.floor),("pulse",lambda:m.pulse(-.4,32))):
        try:
            result[name]=fn()
        except ValueError:
            result[name]=None
    return result


def prepare(key,b,models,book):
    bank=fit.sql.school(key,64,(8,)*b)
    def solve(model):
        trace,_,word,z=fit.net.collect(models[model],book,bank.tape,lambda v:bank.score(v,"blind"))
        return word,z,fit.net.digest(trace.queries,trace.rewards,word,z)
    w0,_,h0=solve("g0")
    w6,z6,h6=solve("g6")
    return bank,w0,w6,z6,[h0,h6]


def run():
    fit.net.deterministic()
    t=perf_counter()
    models=fit.load("blind",json.loads(fit.OUT.read_bytes()))
    book=fit.net.r.load("live")
    data={mode:[] for mode in fit.MODES}
    truth=[]
    records=[]
    for visit in range(1,VISITS+1):
        bank,w0,w6,z6,h=prepare(seed(KEY,"visit",visit),N,models,book)
        row,col=np.nonzero(w0!=w6)
        noise=np.random.default_rng(seed(KEY,"coin",visit)).random(len(row))
        info=dict(solve=h,disputes=len(row),coin=fit.net.digest(noise))
        for mode in fit.MODES:
            values=observations(bank,w0,w6,z6,mode)
            data[mode].append((values,noise))
            info[mode]=fit.net.digest(values)
        truth.append(w6[row,col]==((bank.policy[row]&sql.bits(64)[col])!=0))
        records.append(info)
        print(visit,len(row),round(perf_counter()-t,2),flush=True)
    results={mode:experiment(rows) for mode,rows in data.items()}
    y=np.concatenate(truth)
    for mode,rows in data.items():
        scores=np.concatenate([s for s,_ in rows])
        m=diagnose(scores,y)
        if mode=="strong" and not np.array_equal(scores[:,0],-scores[:,1]):
            raise ArithmeticError("strong selection dependence")
        results[mode]=dict(diagnosis=thresholds(m),paths=results[mode])
    names=["dispute.py","dispute_law.py","dispute_check.py","DISPUTE.md","DISPUTE_TRIAL.md",fit.OUT.name]
    return dict(key=KEY,counts=[len(y),int(y.sum())],records=records,results=results,
                logical_queries_per_arm=N*VISITS*96+65*len(y),seconds=perf_counter()-t,
                hashes={name:sha256((HERE/name).read_bytes()).hexdigest() for name in names})


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    raw=run()
    with OUT.open("x") as file:
        print(json.dumps(raw,indent=2,allow_nan=False),file=file)
