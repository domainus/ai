"""Backward selection of test writers on public rooms, with frozen continuations."""

from hashlib import sha256
import json
from random import Random
import time

import numpy as np

from . import stream_school as sc
from . import stream_writer as w
from .domain import HERE,seed

TRAIN=9278
TAPE=9279
OUT=HERE/f"stream-promotion-{TAPE}.json"
GRADES=("strong","check")
ARMS=("live","zero","fixed","flat","random")
ZERO=("0",)*sc.ROUNDS
SOURCES=["STREAM_SCHOOL.md","stream_school.cpp",
         "stream_school.py","stream_promote.py","stream_writer.py","stream_posterior.cpp",
         "stream_posterior.py","stream_trigger.py","stream_peel.py","stream_peel_check.py",
         "domain.py",w.OUT.name]


def digest(files):
    return {f:sha256((HERE/f).read_bytes()).hexdigest() for f in files}


def program(line):
    if len(line)==20 or line.startswith("~"):
        n,a,b=w.decode(line.removeprefix("~"))
        return (n,-a,-b) if line.startswith("~") else (n,a,b)
    if line=="0":
        return sc.score()
    if line in ("E","J","EJ","A"):
        return sc.score(**dict.fromkeys(line,1))
    if line not in ("TU","FL","RB"):
        raise ValueError("unknown writer")
    return line


def random_line(rng):
    terms=[rng.choice("+-")+str(rng.randint(1,9))+c for c in rng.sample(sc.CUES,6)]
    return str(rng.randint(1,9))+"".join(terms)+"|"


def menus():
    draws=json.loads(w.OUT.read_bytes())["draws"]
    rng=Random(seed("null-writers",TRAIN))
    def expand(raw):
        if len(raw)!=10:
            raise ValueError("writer count")
        return ["0"]+[p for k in raw for p in (k,"~"+k)]
    return ([expand(draws[str(i+1)]["raw"]) for i in range(sc.ROUNDS)],
            [expand([random_line(rng) for _ in range(10)]) for _ in range(sc.ROUNDS)])


def trial(arm,book,slot,line):
    if arm=="flat":
        return (line,)*sc.ROUNDS
    tail=book[slot+1:]
    if arm in ("zero","fixed"):
        tail=(("0" if arm=="zero" else "E"),)*len(tail)
    return ZERO[:slot]+(line,)+tail


def update(arm,book,slot,row,won):
    if arm=="flat":
        return (row[won],)*sc.ROUNDS
    return book[:slot]+(row[won],)+book[slot+1:]


def select(ballot,arm,grade,best):
    values=[a[grade] for a in ballot]
    winner=int(np.argmax(values))
    return -1 if arm=="flat" and values[winner]<=best else winner


def score(rooms,book):
    start=time.perf_counter()
    data=[sc.study(room,TAPE,1,[program(l) for l in book])[0][:,0] for room in rooms]
    x=np.concatenate(data)
    fitted,check,strong=x[:,-18:].reshape(len(x),3,6).sum((0,2)).tolist()
    return dict(fitted=fitted,check=check,strong=strong,nodes=int(x[:,18].sum()),
                millis=round(1000*(time.perf_counter()-start),3))


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    sc.native()
    menu,null=menus()
    rooms=[sc.s.panel(TRAIN,d,96) for d in (6,8,10,12)]
    scores={}
    index={}
    def evaluate(book):
        if book not in index:
            k=len(scores)
            index[book]=k
            scores[k]=dict(book=book,**score(rooms,book))
        return index[book]
    histories={g:{} for g in GRADES}
    start=time.perf_counter()
    for grade in GRADES:
        for arm in ARMS:
            best=-1
            log=[]
            book=ZERO
            for j in reversed(range(sc.ROUNDS)):
                row=(null if arm=="random" else menu)[j]
                ballot=[evaluate(trial(arm,book,j,line)) for line in row]
                won=select([scores[i] for i in ballot],arm,grade,best)
                if won>=0:
                    best=scores[ballot[won]][grade]
                    book=update(arm,book,j,row,won)
                log.append(dict(slot=j,ballot=ballot,winner=won,value=best,book=book))
            histories[grade][arm]=log
            print(grade,arm,book,len(scores),round(time.perf_counter()-start,2),flush=True)
    record=dict(keys=[TRAIN,TAPE],sources=digest(SOURCES),histories=histories,
                panels=384,requests=2304,scores=scores,seconds=time.perf_counter()-start)
    with OUT.open("x") as f:
        print(json.dumps(record,sort_keys=True,allow_nan=False),file=f)


if __name__=="__main__":
    run()
