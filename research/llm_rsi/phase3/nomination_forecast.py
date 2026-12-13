"""Forecast from public frozen directions. No exam data or observed test counts."""
from hashlib import sha256
import json
from math import log, sqrt
from time import perf_counter

import numpy as np
import torch as T

from . import nomination as law, split_fit as f, split_graph as s
from . import twins as t, twins_learn as c
from .domain import HERE, seed

KEY = 8321
OUT = HERE/f"nominated-{KEY}.json"
WORLDS, QUERIES, FIT, REPS = 32,4,1024,128
NAMES = ("source","G0","G1","G3","G6","First6")


def cohort(key,book):
    settings = book["history"]["blind"]
    def recipe(label):
        arm = "first" if label.startswith("First") else "self"
        return T.tensor(settings[int(label[-1])-1][arm]["theta"],dtype=T.float32)
    programs = [s.initial()]+[recipe(k) for k in NAMES[2:]]
    rng = np.random.default_rng(seed("reference",key))
    rows = []
    for offset in range(0,WORLDS,4):
        keys = [(key,"setup",j) for j in range(offset,offset+4)]
        js = np.stack([t.law(k) for k in keys])
        drills = [s.episode(k,j)[0] for k,j in zip(keys,js,strict=True)]
        lesson,_ = s.present(drills,t.P)
        x = t.direction(rng.standard_normal((len(js),QUERIES,t.D)))
        directions = [c.predict(x,js),x]
        directions += [c.predict(x,s.program(lesson,a).numpy()) for a in programs]
        rows.append(np.stack(directions,axis=-2).reshape(-1,len(NAMES)+1,t.D))
    return np.concatenate(rows)


def estimate(key,directions,times):
    """Use a two-normal reference experiment and integrate the raw link counts."""
    rng = np.random.default_rng(seed("forecast",key))
    table = np.asarray(law.panel())
    rho = (directions[:,1:]*directions[:,0:1]).sum(-1)
    if not np.all(np.abs(rho)<1):
        raise ValueError("degenerate directions")
    rows = []
    for cos in rho:
        z,e = rng.standard_normal((2,times,law.N,law.D))
        chosen = z.argmax(-1)
        counts = []
        for c0 in cos:
            prediction = c0*z+sqrt(1-c0*c0)*e
            j = (chosen==prediction.argmax(-1)).sum(-1)
            g = table[j]
            counts.append([j.mean()/law.N,g.mean(),(g**law.K).mean(),g.mean()**law.K])
        rows.append(counts)
    return np.asarray(rows)


def radius():
    cells = 3*len(NAMES)+2
    return sqrt(.5*log(2*cells/.01)*(1/REPS+1/FIT)/(WORLDS*QUERIES))


def forecast():
    start = perf_counter()
    data = f.OUT.read_bytes()
    directions = cohort(KEY,json.loads(data))
    pred = estimate(KEY,directions,FIT)
    return dict(key=KEY,fit=sha256(data).hexdigest(),nominations=law.transitions(),
                directions=directions.tolist(),predictions=pred.tolist(),names=NAMES,
                radius=radius(),means=dict(zip(NAMES,pred.mean(0).tolist(),strict=True)),
                seconds=perf_counter()-start)


if __name__=="__main__":
    result = forecast()
    with OUT.open("x") as dst:
        print(json.dumps(result,separators=(",",":"),allow_nan=False),file=dst)
    print(result["means"],result["radius"],result["seconds"])
