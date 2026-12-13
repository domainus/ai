"""Test the committed 35A predictions on new public portfolio draws."""

from hashlib import sha256
import json
from math import log,sqrt
from time import perf_counter

import numpy as np

from . import peel_forecast as fc,peel,breed_sql as s
from .domain import HERE

KEY,R=9073,16384
OUT=HERE/f"peel-check-{KEY}.json"


def portfolios(size):
    # Discard a row with a duplicate. This conditions independent uniform sets
    # on distinctness without ever enumerating all C(64,8) possibilities.
    rng=np.random.default_rng(KEY)
    reports=np.empty((size,64),np.uint64)
    start=0
    while start<size:
        b=min(512,size-start)
        deck=np.broadcast_to(np.arange(64,dtype=np.uint8),(b,64,64))
        k=rng.permuted(deck,axis=2)[:,:,:8]
        masks=s.bits(64)[k].sum(-1)
        good=(np.diff(np.sort(masks,axis=1),axis=1)!=0).all(1)
        reports[start:start+good.sum()]=masks[good]
        start+=good.sum()
    return reports


def closure(errors,tests):
    # Evaluator shortcut only. Every singleton witness can be peeled in this wave.
    while True:
        miss=errors[:,None]&tests
        remove=np.bitwise_or.reduce(np.where(np.bitwise_count(miss)==1,miss,0),axis=1)
        if not remove.any():
            certified=np.bitwise_or.reduce(np.where(miss==0,tests,0),axis=1)
            return errors,certified
        errors=errors^remove


def metrics(bad,known,clients=None):
    out=dict(labels=float(np.bitwise_count(known).mean()/64),
             remaining=float(np.bitwise_count(bad).mean()/64))
    if clients is not None:
        out["client"]=float(((bad[:,None]&clients)==0).mean())
    return out


def one(errors,order,tests):
    def score(x):
        return ((s.mask(x)[:,None]&tests)==0).sum(1)
    word,known,_=peel.scan(errors,order,score)
    wrong=s.mask(word)
    labels=s.mask(known)
    if (wrong&labels).any():
        raise ArithmeticError("untrue label")
    return wrong,labels


def sample(row,high,panels):
    packed=np.array([int(x,16) for x in row["flags"]],np.uint64)
    bad=np.resize(packed,len(panels))[:,None]&s.bits(64)!=0
    order=np.broadcast_to(np.arange(64),bad.shape)
    if high:
        bad=bad[:,::-1]
        order=order[:,::-1]
    tests,clients=panels[:,:32],panels[:,32:]
    first=one(bad,order,tests)
    last=closure(s.mask(bad),tests)
    if (last[0]&~first[0]).any() or (first[1]&~last[1]).any():
        raise ArithmeticError("closure")
    return dict(once=metrics(*first,clients),closure=metrics(*last,clients))


def teams(rows):
    bank=fc.f.sql.school(fc.KEY,64,(8,)*fc.B)
    data=json.loads(fc.f.OUT.read_bytes())
    models=fc.f.load("blind",data)
    book=fc.f.net.r.load("live")
    outputs={}
    for who in ("g0","g6"):
        trace,_,word,z=fc.f.net.collect(models[who],book,bank.tape,lambda x:bank.score(x,"blind"))
        wrong=word^(bank.policy[:,None]&s.bits(64)!=0)
        order=np.argsort(abs(z),axis=1,kind="stable")
        for sign,idx in (("low",order),("high",order[:,::-1])):
            name=who+"_"+sign
            row=rows[name]
            if (fc.f.net.digest(trace.entry,trace.queries,trace.rewards,word,z)!=row["trace"] or
                    fc.f.net.digest(idx)!=row["order"] or
                    row["flags"]!=[f"{x:016x}" for x in s.mask(np.take_along_axis(wrong,idx,1))]):
                raise ValueError("unmatched anchors")
            bad,labels=one(wrong,idx,bank.clients)
            outputs[name]=dict(once=metrics(bad,labels),
                               closure=metrics(*closure(s.mask(wrong),bank.clients)))
    return outputs


def main():
    fc.f.net.deterministic()
    t=perf_counter()
    plan=json.loads(fc.OUT.read_bytes())
    if any(sha256((HERE/name).read_bytes()).hexdigest()!=h for name,h in plan["hashes"].items()):
        raise ValueError("forecast drift")
    panels=portfolios(R)
    observed={}
    deltas=[]
    for key,row in plan["rows"].items():
        obs=sample(row,key.endswith("_high"),panels)
        print(key,obs,flush=True)
        observed[key]=obs
        deltas.extend(abs(v-row[x][j]) for x,line in obs.items() for j,v in line.items())
    radius=sqrt(log(2*48/.01)/(2*R))
    gate=dict(calibrated=len(deltas)==48 and max(deltas)<=radius,
              crossing=observed["23"]["closure"]["client"]>.5>observed["24"]["closure"]["client"],
              labels=observed["g6_low"]["once"]["labels"]>observed["g6_high"]["once"]["labels"])
    paired=teams(plan["rows"])
    result=dict(forecast=sha256(fc.OUT.read_bytes()).hexdigest(),key=KEY,draws=R,
                portfolios=fc.f.net.digest(panels),observed=observed,teams=paired,
                gate=gate,radius=radius,worst=max(deltas),seconds=perf_counter()-t)
    with OUT.open("x") as stream:
        print(json.dumps(result,allow_nan=False,indent=2),file=stream)
    print(gate,max(deltas),radius,paired)


if __name__=="__main__":
    main()
