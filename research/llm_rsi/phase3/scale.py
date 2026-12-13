"""Measure public responses of real solver revisions at alternative step lengths."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch as T

from . import split_graph as s, split_judge as v, tutor, twins as t, twins_learn
from .domain import HERE, seed

KEY = 8401
OUT = HERE/f"scale-{KEY}.json"
ARMS = ("G0","G1","G3","G6","Live","First","Independent","Source")
GRID = np.array([0.,.25,.5,1.,1.5,2.,3.,4.])
LOOK = np.array([0,3,5])
QUERIES = 32
WORLDS = 8


def directions(history):
    for arm in ARMS:
        a = s.initial()
        for j,row in enumerate(history,1):
            b = T.tensor(row[arm]["theta"],dtype=a.dtype)
            yield (arm,j),a,b-a
            a = b


def probes(key,law,mats):
    tests = tutor.make_tests(key,law,QUERIES)
    nominee = tutor.designate(tests.source,tests.references,mats[0])
    word = tutor.recover(tutor.reveal(tests.graph,nominee),"joint")
    field = tests.targets
    centered = (field[np.arange(len(word))[:,None],np.arange(tutor.c.K),word]
                -field.mean(2)).sum(1).reshape(tests.source.shape)
    candidate = tests.source[None]@mats.numpy()
    benefit = (candidate*centered).sum(-1)
    good = (word==tests.word).reshape(len(law),-1).sum(1)
    return benefit.transpose(1,2,0),good


def line(key,lesson,law,start,delta):
    mats = T.stack([s.program(lesson,start+float(r)*delta) for r in GRID])
    strong = ((mats*law).sum(dim=(-2,-1))/t.D).T.numpy()
    rng = np.random.default_rng(seed("external",key))
    x = t.direction(rng.standard_normal((len(law),128,t.D),dtype=np.float32))
    y = twins_learn.predict(x,law.numpy())
    proposed = twins_learn.predict(x[None],mats.numpy())
    cos = (y*proposed).sum(-1).mean(-1).T
    scout,h = probes((key,"scout"),law,mats)
    jury,u = probes((key,"grade"),law,mats)
    return dict(strong=strong,cos=cos,scout=scout,jury=jury,correct=np.stack([h,u],1))


def three(samples):
    mean = samples.mean(-2)
    first,second = (mean[:,1:]-mean[:,:1]).T
    q = first[:,None]*GRID+(second-2*first)[:,None]*GRID*(GRID-1)/2
    return dict(best3=LOOK[mean.argmax(-1)],quadratic=q.argmax(-1))


def summary(batch):
    ground = batch["strong"]
    mean = ground.reshape(-1,WORLDS,len(GRID)).mean(1)
    def choose(index):
        ans = {}
        for k in ("strong","cos","scout","jury"):
            values = batch[k]
            if values.ndim==3:
                values = values.mean(1)
            ans[k] = float(values[np.arange(len(values)),index].mean())
        return ans
    rules = dict(unit=3,constant=ground.mean(0).argmax(),line=mean.argmax(1).repeat(WORLDS),
                 best=ground.argmax(1),**three(batch["scout"][:,:,LOOK]),
                 full=batch["scout"].mean(1).argmax(1))
    return {k:choose(i) for k,i in rules.items()}


def bank(key,history):
    batches,ids = [],[]
    for i,(ident,x,delta) in enumerate(directions(history)):
        cuts = []
        for j in range(WORLDS//v.WORLDS):
            k = key,i,j
            data = v.school(k,t.P)
            y = line(k,data.lesson,data.ideal,x,delta)
            cuts.append(y)
        batches.extend(cuts)
        ids.append(ident)
        if (i+1)%6==0:
            print("curves",len(ids),flush=True)
    return ids,{k:np.concatenate([p[k] for p in batches]) for k in batches[0]}


def encode(rows):
    return {k:(np.rint(v.astype(float)*10000).astype(np.int32) if k in ("scout","jury")
               else v).tolist() for k,v in rows.items()}


def decode(data):
    return {k:(np.asarray(v)/10000 if k in ("scout","jury") else np.asarray(v))
            for k,v in data.items()}


def main():
    tick = perf_counter()
    raw = tutor.OUT.read_bytes()
    ids,rows = bank(KEY,json.loads(raw)["history"])
    # Keep ordinary histories compact. Per-query scores remain reproducible from key.
    data = encode(rows)
    record = dict(key=KEY,lock=sha256(raw).hexdigest(),ids=ids,data=data,
                  scores=summary(decode(data)),seconds=perf_counter()-tick)
    print(record["scores"],record["seconds"])
    with OUT.open("x") as dst:
        print(json.dumps(record,separators=(",",":"),allow_nan=False),file=dst)


if __name__=="__main__":
    main()
