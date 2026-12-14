"""Public ceiling for feedback from the current compiler. No learned policy."""

from hashlib import sha256
import json
import multiprocessing
from time import perf_counter

import numpy as np

from . import forge_read as r,rule_swap as s
from .domain import HERE

BUILD,READ=9207,9208
OUT=HERE/f"rule-swap-{READ}.json"
ARMS=("start","linear","current","pool")
FILES=("rule_swap_trial.py","rule_swap.py","toggle.py","toggle.cpp","forge.py",
       "forge_read.py","forge_reset.py","rewrite.py","rewrite.cpp","workshop.py","domain.py")


def pack(mask):
    return np.packbits(mask).tobytes().hex()


def run(job):
    g,i=job
    key=(BUILD,i)
    bank=s.site(g,key)
    panels=[s.sample(g,key,j) for j in range(s.f.ROUNDS)]
    masks={"initial":bank.start}
    work={}
    for kind in ARMS:
        start=perf_counter()
        path,rows=s.solve(g,bank,panels,kind)
        work[kind]=dict(log=rows,seconds=perf_counter()-start)
        for j,w in enumerate(path[1:],1):
            masks[kind+str(j)]=w
    # Practice draws are finished before any observations here.
    cases=r.b.exams(g,READ)
    grades={k:r.b.grade(g,bank.bank(v),cases) for k,v in masks.items()}
    grades["base"]=r.b.grade(g,bank.starter,cases)
    return job,(grades,dict(masks={k:pack(m) for k,m in masks.items()},work=work))


def result():
    start=perf_counter()
    jobs=[(g,i) for i in range(r.b.ATTEMPTS) for g in s.f.TARGET]
    with multiprocessing.get_context("spawn").Pool(7) as pool:
        runs=dict(pool.imap_unordered(run,jobs))
    records={g:[runs[g,i][1] for i in range(r.b.ATTEMPTS)] for g in s.f.TARGET}
    tables={k:np.array([[runs[g,i][0][k] for i in range(r.b.ATTEMPTS)] for g in s.f.TARGET])
            for k in runs[jobs[0]][0]}
    report={k:r.stats(tables["base"],v) for k,v in tables.items()}
    final=report["pool6"]["main"]
    controls=[report[k+"6"]["main"] for k in ARMS if k!="pool"]
    d=np.array(final["pass6"])-np.max([x["pass6"] for x in controls],axis=0)
    hits=[report["initial"]["main"]["pass6"][0]]
    records_at=[]
    for j in range(1,7):
        hits.append(report[f"pool{j}"]["main"]["pass6"][0])
        if hits[-1]-max(hits[:-1])>=.005-1e-12:
            records_at.append(j)
    checks=dict(margin=bool((d>=np.array([.02,.01,.01])-1e-12).all()),
                savings=final["percent"]>max(x["percent"] for x in controls),
                late=hits[-1]>max(hits[:-1]),
                growth=len(records_at)>=3,
                frontier=final["star"][0]>max(x["star"][0] for x in controls))
    return dict(build=BUILD,read=READ,history=records,report=report,checks=checks,
                records=records_at,margin=d.tolist(),invalid=0,seconds=perf_counter()-start,
                code={n:sha256((HERE/n).read_bytes()).hexdigest() for n in FILES},
                lengths={k:r.pack(v) for k,v in tables.items()})


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    data=result()
    with OUT.open("x") as file:
        print(json.dumps(data,separators=(",",":"),allow_nan=False,sort_keys=True),file=file)
    print(data["checks"],data["margin"],data["seconds"])
