"""Use independently validated full assignments as the only lessons."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch as T

from . import network, tutor as u, twins_transfer as c
from . import split_graph as s, split_judge as v, twins as t
from .domain import HERE,seed

KEY,COUNT,BOARDS = 8501,64,64
OUT = HERE/f"witness-{KEY}.json"
CAPS = (16,64,256,1024,4096)
ARMS = ("Source","G0","G1","G3","G6","Map")


def evidence(x,field,path):
    keep = path[:,0]>=0
    if np.any(path[keep]>=t.M) or np.any(path[keep]<0) or np.any(path[~keep]!=-1):
        raise ValueError("incomplete witness")
    index = t.M*np.arange(t.K)+path.clip(min=0)
    chosen = field[np.arange(len(x))[:,None],index].mean(1)
    return t.direction(chosen-field.mean(1))*keep[:,None]


def prove(z,matrix,cap):
    score = t.scoring(z.field,c.c.predict(z.x,matrix))
    order = np.argsort(-score,axis=-1,kind="stable")[:,None]
    priorities = np.zeros(order.shape[:-1],dtype=np.int32)
    path,cost = network.solve(z.board,order,priorities,cap)
    return path[:,0],cost[:,0]


def first(keep,count):
    return keep & (keep.cumsum(-1)<=count[...,None])


def teach(x,b,keep):
    update = x.transpose(0,2,1)@(b*keep[...,None])
    skew = T.from_numpy(update-update.transpose(0,2,1))
    return s.view(skew).numpy()


def group(key,teachers):
    data = v.school((key,"context"),t.P)
    law = data.ideal.numpy()
    rows = [t.exercise((key,"demo",i),j,BOARDS) for i,j in enumerate(law)]
    x = np.stack([z.x for z,_ in rows])
    raw = np.stack([evidence(z.x,z.field,label) for z,label in rows])
    students = {"Privileged":teach(x,raw,np.ones(x.shape[:2],dtype=bool))}
    times,stats,subsets = {},{},{}
    for name in ARMS:
        start = perf_counter()
        if name=="Source":
            maps = np.zeros_like(law)
        elif name=="Map":
            maps = law
        else:
            maps = s.program(data.lesson,teachers[name]).numpy()
        fit = perf_counter()-start
        guesses = [prove(z,a,CAPS[-1]) for (z,_),a in zip(rows,maps,strict=True)]
        elapsed = perf_counter()-start-fit
        times[name] = [fit,elapsed]
        hit = np.stack([p[:,0]>=0 for p,_ in guesses])
        used = np.stack([u for _,u in guesses])
        exact = np.stack([(p==target).all(1) for (p,_),(_,target)
                          in zip(guesses,rows,strict=True)])
        directions = np.stack([evidence(z.x,z.field,p) for (p,_),(z,_)
                               in zip(guesses,rows,strict=True)])
        for k in CAPS:
            ok = hit & (used<=k)
            students[f"{name}.{k}"] = teach(x,directions,ok)
            stats[f"{name}.{k}"] = np.stack([ok.sum(1),(exact&ok).sum(1),
                                              np.minimum(used,k).sum(1)],1)
            if name in ("G0","G6"):
                subsets[name,k] = directions,ok
    for k in CAPS:
        count = np.minimum(*(subsets[a,k][1].sum(1) for a in ("G0","G6")))
        for a in ("G0","G6"):
            directions,ok = subsets[a,k]
            students[f"{a}.cut.{k}"] = teach(x,directions,first(ok,count))
    return law,students,stats,times


def deploy(key,law,students):
    rng = np.random.default_rng(seed("demo-questions",key))
    x = t.direction(rng.standard_normal((len(law),len(c.WIDTHS),t.D),dtype=np.float32))
    answers = c.client(key,c.c.predict(x,law))
    rows = {}
    for name,mat in students.items():
        tick = perf_counter()
        marks = c.attempts(answers,c.c.predict(x,mat),[c.CAP]*len(c.WIDTHS))
        rows[name] = dict(**marks,align=((law*mat).sum((-1,-2))/t.D).tolist(),
                          seconds=perf_counter()-tick)
    return rows


def assess(rows):
    a,b = rows["G0.64"],rows["G6.64"]
    gain = np.mean(b["align"])-np.mean(a["align"])
    dif = np.subtract(b["pooled"],a["pooled"])
    return dict(gain=gain,delta=dif.tolist(),depth=[a["depth"][0],b["depth"][0]],
                screen=bool(gain>=.1 and min(dif[:2])>=.02 and b["depth"][0]>a["depth"][0]))


def main():
    start = perf_counter()
    raw = u.f.OUT.read_bytes()
    teachers = u.archive(json.loads(raw))
    network.kernel()
    groups = [group((KEY,i),teachers) for i in range(COUNT//v.WORLDS)]
    def merge(n):
        return {k:np.concatenate([g[n][k] for g in groups]) for k in groups[0][n]}
    law = np.concatenate([g[0] for g in groups])
    times = {a:np.sum([g[3][a] for g in groups],0).tolist() for a in ARMS}
    stats = {k:r.tolist() for k,r in merge(2).items()}
    print("ready",perf_counter()-start,flush=True)
    rows = deploy(KEY,law,merge(1))
    record = dict(key=KEY,fit=sha256(raw).hexdigest(),times=times,stats=stats,
                  rows=rows,screen=assess(rows),seconds=perf_counter()-start)
    with OUT.open("x") as dst:
        print(json.dumps(record,allow_nan=False,separators=(",",":")),file=dst)
    print(record["screen"],record["seconds"])


if __name__=="__main__":
    main()
