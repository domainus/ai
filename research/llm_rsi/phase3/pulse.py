"""A test of escape below immediate majority, with exact randomized quotas."""

from hashlib import sha256
import json
from math import log
from time import perf_counter

import numpy as np

from . import dispute as d
from .dispute_law import logistic

KEYS=(9076,9077)
HORIZON=8
N=40960
PIECES=6
B=384
X0=-.4
K=11.5
OUT=d.HERE/"pulse-9076-77.json"

# Multiplier, retention, floor sequence (units of 1/64), debias.
COLD=(0,)*8
PULSE=(20,)+(0,)*7
ARMS={"cold":(K,0,COLD,False),"gentle":(6.5,0,COLD,False),
      "pulse":(K,0,PULSE,False),"split":(K,0,(5,)*4+(0,)*4,False),
      "late":(K,0,(0,)*4+(20,0,0,0),False),"prior":(K,.5,PULSE,False),
      "heavy":(K,1.,(32,)+(0,)*7,False),"balanced":(K,0,(32,)*8,False),
      "weak":(K,0,(4,)*8,False),"adjust":(K,0,(4,)*8,True)}


def requirement(m,start,k,weight):
    """Infimum exploration floor for a strict one-pulse switch. None if impossible."""
    boundary=m.boundary(k)
    if weight<0 or start>=boundary or start>=0:
        raise ValueError("nonnegative retention and cold lower-basin start required")
    q=logistic(k*start)
    threshold=logistic(boundary)
    target=threshold+weight*(threshold-logistic(start))
    if target>=logistic(m.logit(.5)):
        return None
    qstar=(target*m.c-(1-target)*m.b)/((1-target)*(m.a-m.b)+target*(m.c-m.d))
    return (qstar-q)/(1-2*q)


def combine(x,share,weight):
    return (share+weight*logistic(x))/(1+weight)


def odds(p):
    return log(p/(1-p))


def predict(m):
    rows={}
    for name,(k,w,fs,adjust) in ARMS.items():
        row=[]
        for f in fs:
            x=odds(row[-1]) if row else X0
            q=.5 if adjust else d.action(x,k,f/64)
            row.append(combine(x,logistic(m.logit(q)),w))
        rows[name]=row
    return rows


def submit(assignment,value,q,correct):
    weights=np.sqrt(abs(value))
    if correct:
        weights/=2*np.where(assignment,q,1-q)
    new=np.where(assignment,value>0,value<0)
    pos=float(weights[new].sum())
    neg=float(weights[~new].sum())
    if min(pos,neg)<=0:
        raise ArithmeticError("missing class")
    return pos,neg


def draw(k,x,f,tape):
    """Override exactly two blocks of length N*f/64. Other choices are Bernoulli."""
    rank,coin=tape
    if not 0<=f<=32 or len(rank)%64 or rank.shape!=coin.shape:
        raise ValueError("override count")
    n=len(rank)*f//64
    take=np.where(rank<2*n,rank<n,coin<logistic(k*x))
    return take,(2*n)


def train(paths,scores,tape,g):
    for name,(k,w,fs,adjust) in ARMS.items():
        trace=paths[name]
        x=odds(trace[-1]["p"]) if trace else X0
        q=d.action(x,k,fs[g]/64)
        take,paid=draw(k,x,fs[g],tape)
        value=scores[np.arange(len(take)),take.astype(int)]
        a,b=submit(take,value,q,adjust)
        p=combine(x,a/(a+b),w)
        trace.append(dict(q=q,override=paid,selected=int(take.sum()),mass=[a,b],p=p,
                          visible=int((value!=0).sum()),digest=d.fit.net.digest(take,value)))


def batch(key,g,models,book):
    scores=[]
    right=[]
    refs=[]
    for j in range(PIECES):
        panel,w0,w6,z6,h=d.prepare(d.seed(key,g,j),B,models,book)
        i,c=np.nonzero(w0!=w6)
        right.append(w6[i,c]==((panel.policy[i]&d.sql.bits(64)[c])!=0))
        scores.append(d.observations(panel,w0,w6,z6,"blind"))
        refs.extend(h)
    rng=np.random.default_rng(d.seed(key,g,"sample"))
    length=sum(map(len,right))
    ix=rng.choice(length,N,replace=False)
    values=np.concatenate(scores)[ix]
    labels=np.concatenate(right)[ix]
    tape=(rng.permutation(N),rng.random(N))
    manifest=dict(disputes=length,solvers=refs,hash=d.fit.net.digest(ix,values,labels,*tape))
    return values,labels,tape,manifest


def study(key,models,book):
    rows={name:[] for name in ARMS}
    logs=[]
    truth=[]
    raw=[]
    start=perf_counter()
    for g in range(HORIZON):
        scores,y,tape,manifest=batch(key,g,models,book)
        train(rows,scores,tape,g)
        logs.append(manifest)
        truth.append(y)
        raw.append(scores)
        print(key,g+1,round(perf_counter()-start,2),flush=True)
    y=np.concatenate(truth)
    m=d.diagnose(np.concatenate(raw),y)
    try:
        boundary=dict(first_fold=m.critical(),pulse=requirement(m,X0,K,0),
                      retained=requirement(m,X0,K,.5),heavy=requirement(m,X0,K,1.),floor=m.floor)
    except (ArithmeticError,ValueError):
        boundary={}
    return dict(key=key,truth=int(y.sum()),logs=logs,paths=rows,seconds=perf_counter()-start,
                mass=vars(m),**boundary)


def main():
    d.fit.net.deterministic()
    if OUT.exists():
        raise FileExistsError(OUT)
    models=d.fit.load("blind",json.loads(d.fit.OUT.read_bytes()))
    book=d.fit.net.r.load("live")
    files=(*json.loads(d.OUT.read_bytes())["hashes"],d.OUT.name,"pulse.py","pulse_check.py","PULSE.md")
    hashes={name:sha256((d.HERE/name).read_bytes()).hexdigest() for name in files}
    studies=[study(key,models,book) for key in KEYS]
    with OUT.open("x") as f:
        print(json.dumps(dict(hashes=hashes,studies=studies),indent=2,allow_nan=False),file=f)


if __name__=="__main__":
    main()
