"""Public 46A. Test one first-order LoRA improvement before any meta-training."""

import json
from time import perf_counter

import numpy as np
import torch

from . import factor_cases as c, factor_search as s, factor_fit as fit
from . import factor_lora as lm, factor_panel as ev
from .domain import HERE, seed

TRAIN, DEPLOY = 9237, 9238
FILE = HERE/f"factor-trial-{DEPLOY}.json"
STEPS, BATCH, TRIES, COUNT = 96,48,8,32
RATES = dict(qwen=.0006, free=.00016, table=.15, blend=.0006,
             direct=.15, random=.0006)


def jobs(t):
    return [c.sample(10+i%5,1.2,[TRAIN,t,i]) for i in range(BATCH)]


def train(head, arm):
    start=perf_counter()
    base = head.base
    if arm in ("blend","direct"):
        base=torch.tensor(24*s.local("both"),dtype=torch.float32)
    if arm in ("table","direct"):
        params=(torch.zeros_like(base,requires_grad=True),)

        def compute():
            return base+params[0]
    else:
        params=head.init(TRAIN)
        order=np.arange(s.DIM)
        if arm=="random":
            np.random.default_rng(seed("scramble",TRAIN)).shuffle(order)

        def compute():
            return base+(head(params,arm!="free")-head.base)[order]

    opt=torch.optim.Adam(params,lr=RATES[arm])
    trajectory={}
    trace=[]
    for t in range(1,STEPS+1):
        z=compute()
        grad,info=fit.estimate(jobs(t),z.detach().numpy(),[TRAIN,t],TRIES)
        opt.zero_grad()
        z.backward(torch.tensor(grad.mean(0),dtype=torch.float32))
        opt.step()
        if t%16==0:
            trajectory[t]=compute().detach().numpy().copy()
        trace.append(info)
    return trajectory, dict(trace=trace,params=lm.digest(params),
                            seconds=perf_counter()-start)


def static(head):
    tables={"start":head.base.numpy(),"scale":4*head.base.numpy()}
    for name in (*ev.GREEDY,"mass","dual","count"):
        for q in (24,96) if name!="count" else (8,):
            tables[name+str(q)]=q*s.local(name)
    return tables


def main():
    torch.set_num_threads(1)
    s.native()
    start=perf_counter()
    head=lm.Head()
    tables=static(head)
    history={}
    for name in RATES:
        path,item=train(head,name)
        history[name]=item
        tables[name]=path[STEPS]
        if name=="qwen":
            tables.update({"step"+str(k):v for k,v in path.items() if k<STEPS})
        print("train",name,round(item["seconds"],2))
    refs=ev.generate(DEPLOY,COUNT)
    print("references",len(refs),round(perf_counter()-start,2))
    scores={}
    for name,table in tables.items():
        stats=ev.evaluate(table,DEPLOY,COUNT,refs)
        scores[name]=stats
        print(name,np.round(100*np.array(stats["mean"]),2),stats["star"],
              round(stats["excess"],3))
    data=dict(source=TRAIN,deploy=DEPLOY,model=head.meta,training=history,
              reference=refs,tables={k:v.tolist() for k,v in tables.items()},
              scores=scores,total_seconds=perf_counter()-start)
    with FILE.open("x") as out:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=out)


if __name__=="__main__":
    main()
