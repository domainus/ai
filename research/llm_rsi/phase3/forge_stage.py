"""Public postmortem only. Cross each snapshot with every stage of a fixed build."""

from hashlib import sha256
import json
import multiprocessing
from time import perf_counter

import numpy as np

from . import forge_read as m
from .forge_reset import BUILD,READ,exams,grade,snapshot,f,HERE

OUT=HERE/"forge-stage-9203.json"
PATHS={"sequence":(1,2,3,4,5,6),"reverse":(6,5,4,3,2,1),
       "late":(0,0,0,6,6,6),"early":(6,6,6,0,0,0)}


def swap(arg):
    g,i=arg
    a,_=snapshot()
    w=[a[f"g{k}"] for k in range(7)]
    key=(BUILD,i)
    cases=exams(g,READ)
    bank=f.r.initial(g,f.WIDTH)
    totals=[]
    for j in range(f.ROUNDS):
        book=f.opening(g,key,j,bank)
        candidates=[book.apply(g,book.slate(policy))[0] for policy in w]
        totals.append([int(grade(g,new,cases)[:2].sum()) for new in candidates])
        bank=candidates[0]
    plans={}
    for name,pattern in PATHS.items():
        a=f.r.initial(g,f.WIDTH)
        for j,k in enumerate(pattern):
            a=f.greedy(g,key,a,w[k],j)[0]
        plans[name]=grade(g,a,cases)
    return arg,totals,sha256(repr(bank).encode()).hexdigest(),plans


def run():
    start=perf_counter()
    raw=json.loads(m.OUT.read_bytes())
    base=m.unpack(raw["raw"]["base"])
    fixed=m.unpack(raw["raw"]["g0"])
    for name,data in raw["raw"].items():
        if m.stats(base,m.unpack(data))!=raw["report"][name]:
            raise ArithmeticError("lengths do not reproduce score")
    if m.screen(raw["report"])!=raw["gate"]:
        raise ArithmeticError("gate")
    totals=np.zeros((len(f.TARGET),m.b.ATTEMPTS,f.ROUNDS,7),int)
    plans={k:np.zeros_like(base) for k in PATHS}
    jobs=[(g,i) for i in range(m.b.ATTEMPTS) for g in f.TARGET]
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        for (g,i),rows,digest,results in pool.imap_unordered(swap,jobs):
            h=f.TARGET.index(g)
            if (raw["work"]["g0"][h*m.b.ATTEMPTS+i]["digest"]!=digest or
                    fixed[h,i,:2].sum()!=rows[-1][0]):
                raise ArithmeticError("anchor mismatch")
            totals[h,i]=rows
            for name,y in results.items():
                plans[name][h,i]=y
    return dict(totals=totals.tolist(),report={k:m.stats(base,y) for k,y in plans.items()},
                plans={k:m.pack(y) for k,y in plans.items()},seconds=perf_counter()-start,
                original=sha256(m.OUT.read_bytes()).hexdigest())


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    data=run()
    with OUT.open("x") as out:
        print(json.dumps(data,separators=(",",":"),allow_nan=False,sort_keys=True),file=out)
    a=np.array(data["totals"]).sum((0,1))
    print(a[:,0:1]-a)
    for k,v in data["report"].items():
        print(k,v["main"])
