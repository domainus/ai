"""Revisit full-path credit at a storage budget close to deployment."""

from hashlib import sha256
import json
from multiprocessing import get_context
from time import perf_counter

import numpy as np

from . import carryword_build as t
from .domain import HERE,seed

OUT=HERE/"carryword-short-9206.json"
ARMS=("adaptive_back","cut_back","cut_freq","cut_keep","prune","refill")


def build(g,pages,p,ties,arm):
    if arm not in ARMS:
        raise ValueError(arm)
    begin=perf_counter()
    scanned=steps=events=0
    starter=t.f.r.initial(g,9)
    words=sum(pages,[])
    ids=np.arange(len(p))
    chosen=[]
    def members():
        return tuple(p[j] for j in ids)
    def top(score,k):
        return ids[list(t.f.select(score,k,ties[ids]))]
    def profile(installed):
        _,h,_,_=t.f.r.profile(g,installed,words,members())
        return 4*np.log1p(h[len(installed):])-.5*np.array([len(p[j][0]) for j in ids])
    if arm in ("adaptive_back","refill"):
        bank=starter
        for page in pages:
            if arm=="adaptive_back":
                score,h,u=t.c.backward(g,bank,page,members())
                scanned+=2*len(page)
                events+=int(h.sum())
                steps+=int(u.sum())
            else:
                score=profile(bank)
                scanned+=len(words)
            block=top(score,16)
            chosen.extend(block)
            bank+=tuple(p[j] for j in block)
            ids=ids[~np.isin(ids,block)]
    else:
        rank=profile(starter)
        scanned+=len(words)
        ids=top(rank,384 if arm=="prune" else 192)
        if arm in ("cut_back","cut_freq"):
            effect,h,u=t.c.backward(g,starter,words,members())
            scanned+=2*len(words)
            events+=int(h.sum())
            steps+=int(u.sum())
            ids=top(effect if arm=="cut_back" else h,96)
        elif arm=="cut_keep":
            ids=top(rank[ids],96)
        else:
            for k in (224,144,96):
                _,h=t.f.r.reduce(g,starter+members(),words)
                scanned+=len(words)
                ids=top(h[len(starter):],k)
        chosen=list(ids)
    if len(set(chosen))!=len(chosen) or len(chosen)!=96:
        raise ArithmeticError("storage")
    return starter+tuple(p[j] for j in chosen),dict(ids=list(map(int,chosen)),scans=scanned,
           steps=steps,continuations=events,seconds=perf_counter()-begin)


def run(job):
    g,i=job
    p=t.f.full(g,9)[len(t.f.r.initial(g,9)):]
    pages=t.inputs(g,i)
    ties=np.random.default_rng(seed("switch",t.BUILD,i,g)).random(len(p))
    inputs=t.b.exams(g,t.READ)
    result={}
    for arm in ARMS:
        bank,row=build(g,pages,p,ties,arm)
        result[arm]=(t.b.grade(g,bank,inputs),row)
    return job,result


def check():
    begin=perf_counter()
    prev=json.loads(t.OUT.read_bytes())
    base=t.report.unpack(prev["raw"]["base"])
    jobs=[(g,i) for g in t.f.TARGET for i in range(t.b.ATTEMPTS)]
    with get_context("spawn").Pool(7) as pool:
        output=dict(pool.imap_unordered(run,jobs))
    raw,report,work={},{},{}
    for arm in ARMS:
        y=np.array([output[k][arm][0] for k in jobs]).reshape(t.report.SHAPE)
        raw[arm]=t.report.pack(y)
        report[arm]=t.report.stats(base,y)
        work[arm]=[output[k][arm][1] for k in jobs]
        print(arm,report[arm]["main"],flush=True)
    if raw["cut_keep"]!=prev["raw"]["table"]:
        raise ArithmeticError("different initial profiles")
    return dict(previous=sha256(t.OUT.read_bytes()).hexdigest(),read=t.READ,build=t.BUILD,
                checked=int(base.size*len(ARMS)),invalid=0,raw=raw,work=work,
                report=report,seconds=perf_counter()-begin)


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    data=check()
    with OUT.open("x") as file:
        print(json.dumps(data,allow_nan=False,sort_keys=True,separators=(",",":")),file=file)
