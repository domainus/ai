"""49A. Can a proof library help the compiler write a better subsequent library?"""

from collections import Counter
from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import pocket as p,pocket_engine as s
from .domain import HERE

KEYS=(9312,9313)
STEPS=6
SLOTS=48
CASES=128
WIDTHS=(10,12,14)
TRIES=16
BUDGET=160


def suite(key,w,h,n,tries=1):
    boards=[p.board((key,i),w,h,round(w*h*.92/4)) for i in range(n)]
    return [b for b in boards for _ in range(tries)],[p.seed(key,i) for i in range(n*tries)]


def small(c):
    return next(m for x,y,m in c if x==y==0).bit_count()<=4


def fit(key):
    counts={name:Counter() for name in ("static","live")}
    paths={"g0":()}
    rounds=[]
    depth={}
    for g in range(1,STEPS+1):
        boards,keys=suite([key,g],10+(g%2),10,CASES)
        info={}
        for name in ("static","live") if g%2 else ("live","static"):
            bank=paths[f"g{g-1}"] if name=="live" else ()
            old=[depth[c] for c in bank]
            start=perf_counter()
            r=s.run(boards,keys,96,bank,log=96,policy=6)
            fresh=Counter()
            for c,bits in r["proofs"]:
                if small(c):
                    fresh[c]+=1
                    if name=="live":
                        cost=1+max((old[k] for k in p.bit_ids(bits)),default=0)
                        depth[c]=min(depth.get(c,cost),cost)
            counts[name].update(fresh)
            counts[name].update(dict(zip(bank,r["uses"].tolist())))
            current=tuple(k for k,_ in counts[name].most_common(SLOTS))
            paths[("g" if name=="live" else "s")+str(g)]=current
            info[name]=dict(wall=perf_counter()-start,kernel=r["seconds"],stats=r["stats"],
                            distinct=len(fresh),total=len(counts[name]))
        chosen=paths[f"g{g}"]
        info.update(depths=[depth[c] for c in chosen],deepest=max(depth.values()),
                    shared=len(set(chosen)&set(paths[f"s{g}"])),
                    distinct_from_static=sum(c not in counts["static"] for c in chosen))
        rounds.append(info)
    return paths,rounds


def rates(h):
    return [sum(1-comb(TRIES-x,k)/comb(TRIES,k) for x in h)/len(h) for k in (1,4,16)]


def run(key):
    paths,rounds=fit(key)
    if paths["g1"]!=paths["s1"]:
        raise ArithmeticError("different first rounds")
    rows={}
    for w in WIDTHS:
        data=suite([key,"transfer",w],w,w,CASES,TRIES)
        names=["plain","g0","extra","g1"]+[name+str(i) for i in range(2,7) for name in "sg"]
        np.random.default_rng(p.seed(key,w)).shuffle(names)
        for name in names:
            start=perf_counter()
            r=s.run(*data,BUDGET*(2 if name=="extra" else 1),paths.get(name,()),
                    policy=0 if name=="plain" else 2)
            h=(r["counts"][:,0].reshape(-1,TRIES)==1).sum(1).tolist()
            visits=r["counts"][:,1].reshape(-1,TRIES).sum(1).tolist()
            rows.setdefault(name,{})[w]=dict(wall=perf_counter()-start,kernel=r["seconds"],
                                            stats=r["stats"],uses=r["uses"].tolist(),
                                            successes=h,nodes=visits,rates=rates(h))
    brief={}
    for name,d in rows.items():
        y=np.array([d[w]["rates"] for w in WIDTHS])
        brief[name]=dict(rates=y.mean(0).tolist(),
                         star=[max((w for w,v in zip(WIDTHS,row) if v>=.5),default=None)
                               for row in y.T],nodes=sum(v["stats"]["nodes"] for v in d.values()),
                         kernel=sum(v["kernel"] for v in d.values()),
                         wall=sum(v["wall"] for v in d.values()))
    return dict(rounds=rounds,paths=paths,rows=rows,brief=brief)


if __name__=="__main__":
    out=HERE/"pocket-9312.json"
    sources={name:sha256((HERE/name).read_bytes()).hexdigest() for name in
             ("domain.py","pocket.py","pocket_engine.py","pocket.cpp","pocket_trial.py")}
    s.native()
    records={}
    for key in KEYS:
        records[key]=run(key)
        print(key,{k:records[key]["brief"][k] for k in ("g0","s6","g6","extra")})
    with out.open("x") as f:
        json.dump(dict(records=records,sources=sources),f,sort_keys=True,allow_nan=False)
        f.write("\n")
