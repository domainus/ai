"""A rule learns to supply its own targets on the next cohort of fresh compilers."""

from time import perf_counter

import numpy as np
import torch

from . import factor_credit as c, factor_search as s, factor_lora as lm
from .factor_risk import Panel, moments, unit

STEPS, BATCH, TRIES = 16,32,6
DEPTH = 6
INITIAL = c.BASIS["reward"]
HISTORY = ("live","anchor","passive","fixed","stop")


def student(head, key, rule, start="qwen", rate=.0006, steps=STEPS, control=None):
    tic=perf_counter()
    state=head.init(key)
    base=head.base if start=="qwen" else torch.tensor(24*s.local("both"),dtype=torch.float32)
    opt=torch.optim.Adam(state,lr=rate)
    panel=Panel.empty(len(rule))
    work=[]
    def read():
        return base+(head(state)-head.base)
    for i in range(steps):
        z=read()
        raw,stats=c.collect(z.detach().numpy(),[key,i],BATCH,TRIES,control=control)
        panel.add(Panel(*moments(raw)))
        opt.zero_grad()
        z.backward(torch.tensor(rule@raw.mean(0),dtype=torch.float32))
        opt.step()
        work.append(stats)
    result=read().detach().numpy()
    record=dict(elapsed=perf_counter()-tic,work=work,params=lm.digest(state),
                a=panel.a.tolist(),f=panel.f.tolist())
    return result,panel,record


def evolution(head,key,mode):
    if mode not in HISTORY:
        raise ValueError(mode)
    pool=Panel.empty(len(INITIAL))
    chain=[INITIAL]
    track=[]
    for g in range(1,DEPTH+1):
        prev=chain[-1]
        collector={"passive":INITIAL,"fixed":c.BASIS["early"],
                   "stop":chain[min(1,g-1)]}.get(mode,prev)
        _,evidence,rec=student(head,[key,g],collector)
        pool.add(evidence)
        op,values=pool.operator()
        grade=INITIAL if mode=="anchor" else prev
        new=unit(op@grade)
        rec.update(collector=collector.tolist(),grade=grade.tolist(),
                   spectrum=values.tolist(),rule=new.tolist())
        chain.append(new)
        track.append(rec)
    # Pure offline alternatives can use the final corpus any number of times.
    return chain,track,{"once":unit(op@INITIAL),
                        "power":unit(np.linalg.matrix_power(op,DEPTH)@INITIAL)}
