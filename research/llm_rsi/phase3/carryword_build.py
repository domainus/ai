"""Fixed four-wire algorithms with one pooled or six disjoint profile batches."""

from multiprocessing import get_context
from time import perf_counter
import json

import numpy as np

from . import forge as f, forge_read as report, forge_reset as b, rewrite_credit as c
from .domain import HERE, seed

BUILD,READ=9205,9206
OUT=HERE/f"carryword-build-{READ}.json"
ARMS=("short","freq","table","fit","count","forward","backward","single",
      "adaptive","adaptive_count","adaptive_single","adaptive_forward")


def inputs(g,i):
    key=(BUILD,i)
    return [f.w.programs(("observe",key,j),g,7,72,96)+
            f.w.programs(("judge",key,j),g,9,160,192)
            for j in range(f.ROUNDS)]


def build(g,pages,p,noise,name):
    bank=f.r.initial(g,f.WIDTH)
    begin=perf_counter()
    work=dict(replays=0,continuations=0,suffix_steps=0,inputs=0,scans=0)
    selected=[]
    ids=np.arange(len(p))
    adaptive=name.startswith("adaptive")
    batches=pages if adaptive else [sum(pages,[])]
    for batch in batches:
        options=tuple(p[i] for i in ids)
        lengths=np.array([len(u) for u,v in options])
        work["scans"]+=len(batch)
        if name=="short":
            score=-lengths
            work["scans"]=0
        elif name in ("forward","backward","adaptive_forward"):
            lab=c.measure(g,bank,batch,options)
            score=lab.gain[int(name=="backward")]
            # Both directions executed even if the score reads only one.
            work["continuations"]+=int(lab.events.sum())
            work["suffix_steps"]+=int(lab.replay_steps.sum())
            work["inputs"]+=int(lab.replay_inputs.sum())
            work["scans"]+=3*len(batch)
        elif name in ("freq","fit"):
            _,h=f.r.reduce(g,bank+options,batch)
            hits=h[len(bank):]
            score=hits if name=="freq" else 4*np.log1p(hits)-.5*lengths
        else:
            replay=name.endswith("single")
            _,h,gains,extra=f.r.profile(g,bank,batch,options,replay)
            work["replays"]+=extra
            hits=h[len(bank):]
            if replay:
                score=gains
            elif name.endswith("count"):
                score=hits
            else:
                score=4*np.log1p(hits)-.5*lengths
        order=f.select(score,(f.ROUNDS*f.SLOTS)//len(batches),noise[ids])
        selected.extend(ids[list(order)].tolist())
        bank+=tuple(options[i] for i in order)
        ids=np.delete(ids,order)
    if len(selected)!=96 or len(set(selected))!=96:
        raise ArithmeticError("bad slate")
    return bank,dict(**work,ids=selected,seconds=perf_counter()-begin)


def run(job):
    g,i=job
    base=f.r.initial(g,f.WIDTH)
    full=f.full(g,f.WIDTH)
    p=full[len(base):]
    cases=b.exams(g,READ)
    pages=inputs(g,i)
    noise=np.random.default_rng(seed("switch",BUILD,i,g)).random(len(p))
    rows={}
    if not i:
        for name,bank in [("base",base),("full",full)]:
            rows[name]=(b.grade(g,bank,cases),{})
    for name in ARMS:
        bank,receipt=build(g,pages,p,noise,name)
        rows[name]=(b.grade(g,bank,cases),receipt)
    return job,rows


def collect():
    begin=perf_counter()
    jobs=[(g,i) for i in range(b.ATTEMPTS) for g in f.TARGET]
    with get_context("spawn").Pool(7) as pool:
        result=dict(pool.imap_unordered(run,jobs))
    raw={}
    work={}
    summaries={}
    for name in ("base","full",*ARMS):
        order=[(g,i if name in ARMS else 0) for g in f.TARGET for i in range(b.ATTEMPTS)]
        y=np.stack([result[k][name][0] for k in order]).reshape(report.SHAPE)
        if name in ARMS:
            work[name]=[result[k][name][1] for k in order]
        raw[name]=report.pack(y)
        if name=="base":
            base=y
        summaries[name]=report.stats(base,y)
        print(name,summaries[name]["main"],flush=True)
    return dict(build=BUILD,read=READ,seconds=perf_counter()-begin,invalid=0,work=work,
                raw=raw,report=summaries,order=f.TARGET,shape=report.SHAPE,
                checked=sum(map(len,result.values()))*len(b.PANELS)*b.PER)


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    result=collect()
    with OUT.open("x") as file:
        print(json.dumps(result,separators=(",",":"),sort_keys=True,allow_nan=False),file=file)
    print(result["seconds"])
