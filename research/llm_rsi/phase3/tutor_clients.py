"""Evaluate frozen optimizer programs after erasing every solver and all training state."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch as T

from . import split_graph as s, split_reset as past, tutor, twins as t
from . import twins_learn as c, twins_transfer as u
from .domain import HERE, seed

KEY = 8342
OUT = HERE/f"tutor-{KEY}.json"


def programs(history):
    rules = {"blank":s.initial()}
    for g,row in enumerate(history,1):
        for name,values in row.items():
            if g==len(history) or name in ("Live","First","Fork0","Fork1"):
                rules[f"{name}.{g}"] = T.tensor(values["theta"],dtype=T.float32)
    return rules


def reset(key,rules,count=64):
    ids,uniq = {},{}
    for k,theta in rules.items():
        stamp = theta.contiguous().numpy().tobytes()
        ids[k] = uniq.setdefault(stamp,(len(uniq),theta))[0]
    matrices,worlds = [],[]
    times = np.zeros(len(uniq))
    for first in range(0,count,4):
        keys = [(key,"reset",i) for i in range(first,min(first+4,count))]
        laws = [t.law(k) for k in keys]
        practice = [s.episode(k,j)[0] for k,j in zip(keys,laws,strict=True)]
        data,_ = s.present(practice,t.P)
        rows = []
        for j,theta in uniq.values():
            tick = perf_counter()
            rows.append(s.program(data,theta).numpy())
            times[j] += perf_counter()-tick
        matrices.append(np.stack(rows))
        worlds.extend(laws)
        print("reset",len(worlds),len(uniq),flush=True)
    return ids,np.concatenate(matrices,axis=1),np.stack(worlds),times.tolist()


def measure(key,mats,ideal,ids,long=past.LONG):
    rng = np.random.default_rng(seed("pupil-client",key))
    width = len(u.WIDTHS)
    x = t.direction(rng.standard_normal((len(ideal),width+c.PROBES,t.D),dtype=np.float32))
    y = c.predict(x,ideal)
    inputs = u.client(key,y)
    def evaluate(matrix,cap):
        tick = perf_counter()
        forecast = c.predict(x,matrix)
        hit = u.attempts(inputs,forecast,[cap]*width)
        cos = (y[:,width:]*forecast[:,width:]).sum(-1).mean(1)
        return dict(**hit,cosine=cos.tolist(),seconds=perf_counter()-tick,cap=cap)
    results = [evaluate(a,u.CAP) for a in mats]
    for cap in long:
        ids[f"extra.{cap}"] = len(results)
        results.append(evaluate(mats[ids["blank"]],cap))
        print("extra",cap,results[-1]["seconds"],flush=True)
    return results


def score(ids,results):
    def wins(a,b):
        return bool((u.units(results[ids[a]])[:2]>u.units(results[ids[b]])[:2]).all())
    age = [wins(f"{a}.6",f"{b}.6") for a,b in
           (("G1","G0"),("G3","G1"),("G6","G3"),("G6","First6"))]
    joint = [wins(f"G{i}.6",f"Sep{i}.6") for i in (0,6)]
    rising,forks = [],[]
    last = "blank"
    for g in range(1,7):
        name = f"Live.{g}"
        if wins(name,last):
            rising.append(g)
            if g>=3 and all(wins(name,f"Fork{i}.{g}") for i in (0,1)):
                forks.append(g)
        last = name
    final = [wins(last,k) for k in ("G0.6","First.6")]
    return dict(age=age,joint=joint,rising=rising,forks=forks,final=final,
                recursive=(len(rising)>=3 and len(forks)>=2 and all(final)))


def main():
    start = perf_counter()
    raw = tutor.OUT.read_bytes()
    book = json.loads(raw)
    if book["key"]!=tutor.KEY or book["archive"]!=sha256(tutor.f.OUT.read_bytes()).hexdigest():
        raise ValueError("teacher lock")
    ids,mats,truth,times = reset(KEY,programs(book["history"]))
    data = measure(KEY,mats,truth,ids)
    result = dict(key=KEY,fit=sha256(raw).hexdigest(),ids=ids,times=times,rows=data,
                  screen=score(ids,data),seconds=perf_counter()-start)
    print(result["screen"],result["seconds"])
    with OUT.open("x") as dst:
        print(json.dumps(result,separators=(",",":"),allow_nan=False),file=dst)


if __name__=="__main__":
    main()
