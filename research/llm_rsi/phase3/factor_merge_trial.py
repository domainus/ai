"""Public 46B. Change credit assignment, holding trajectories per batch fixed in count."""

from time import perf_counter
import json

import numpy as np
import torch

from . import factors as f, factor_search as s, factor_fit as ft
from . import factor_panel as ev, factor_blame as b, factor_lora as lm
from .domain import HERE

TRAIN, DEPLOY = 9242,9243
FILE = HERE/f"factor-merge-{DEPLOY}.json"
STEPS, BATCH, TRIES, COUNT = 64,32,8,32
METHODS = dict(qwen=("reward","avoid","random","early"),
               blend=("reward","avoid","random","early","late","replace","next","rejected"),
               direct=("reward","avoid","random","early","late","next"))


def train(head,arm,how):
    start = perf_counter()
    base = head.base if arm=="qwen" else torch.tensor(24*s.local("both"),dtype=torch.float32)
    if arm=="direct":
        weights = (torch.zeros_like(base,requires_grad=True),)
        def policy():
            return base+weights[0]
    else:
        weights = head.init(TRAIN)
        def policy():
            return base+(head(weights)-head.base)
    opt = torch.optim.Adam(weights,lr=.15 if arm=="direct" else .0006)
    trace = []
    for t in range(1,STEPS+1):
        jobs=[f.sample(10+i%5,1.2,[TRAIN,t,i]) for i in range(BATCH)]
        z=policy()
        raw=z.detach().numpy()
        if how=="reward":
            g,info=ft.estimate(jobs,raw,[TRAIN,t],TRIES)
        elif how=="next":
            g,info=b.teach(jobs,raw,[TRAIN,t],"avoid",TRIES,"next")
        else:
            g,info=b.teach(jobs,raw,[TRAIN,t],how,TRIES)
        if how not in ("reward","rejected") and info["losses"]!=info["signals"]:
            raise ArithmeticError("dropped an exchange")
        opt.zero_grad()
        z.backward(torch.tensor(g.mean(0),dtype=torch.float32))
        opt.step()
        trace.append(info)
    return policy().detach().numpy(), dict(trace=trace,params=lm.digest(weights),
                                          seconds=perf_counter()-start)


def main():
    torch.set_num_threads(1)
    if FILE.exists():
        raise FileExistsError(FILE)
    s.native()
    head=lm.Head()
    start=perf_counter()
    tables = dict(start=head.base.numpy(),both=24*s.local("both"),
                  best1=96*s.local("average"),best16=24*s.local("scarce"))
    record={}
    for arm,methods in METHODS.items():
        for how in methods:
            key=arm+"_"+how
            tables[key],record[key]=train(head,arm,how)
            print(key,round(record[key]["seconds"],2))
    refs=ev.generate(DEPLOY,COUNT)
    scores={}
    for name,table in tables.items():
        stats=ev.evaluate(table,DEPLOY,COUNT,refs)
        scores[name]=stats
        print(name,np.round(100*np.array(stats["mean"]),2),stats["star"],
              round(stats["excess"],3))
    data=dict(source=TRAIN,deploy=DEPLOY,model=head.meta,training=record,
              reference=refs,tables={k:v.tolist() for k,v in tables.items()},
              scores=scores,total_seconds=perf_counter()-start)
    with FILE.open("x") as out:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=out)


if __name__=="__main__":
    main()
