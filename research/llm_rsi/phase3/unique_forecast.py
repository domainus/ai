"""Forecast from synthetic binary trees first. Then use the ordinary solver on fresh schemas."""

from hashlib import sha256
import json
from math import log,sqrt
from sys import argv
from time import perf_counter

import numpy as np

from . import unique_mix as mix,unique_orbit as o

s=o.sweep.s
u=s.u
N,T=11,22
METHODS=("balance","review","stars","all_stars","exhaustive")
KEY=9101
TAPE=u.seed("counterfactual",KEY)
PER=1536
FORECAST=u.HERE/f"unique-orbits-{KEY}.json"
CHECK=u.HERE/f"unique-retries-{KEY+1}.json"


def sources():
    names=("unique.py","unique.cpp","unique_split.cpp","unique_split.py","unique_screen.py",
           "unique_sweep.py","unique_menu.py","unique_orbit.cpp","unique_orbit.py",
           "unique_mix.py","unique_forecast.py","UNIQUE_ORBIT.md","domain.py")
    return {p:sha256((u.HERE/p).read_bytes()).hexdigest() for p in names}


def forecast():
    start=perf_counter()
    tab=o.orbits(N)
    print(len(tab.size),"shapes",int(tab.size.sum()),"sets",flush=True)
    all_hits=[]
    estimates={}
    for mode in METHODS:
        clock=perf_counter()
        x,work=o.census(N,T,mode,TAPE)
        rows=tab.grade(x)
        all_hits.append(x)
        estimates[mode]=dict(hits=x.tolist(),work=work,rows=rows.tolist(),mean=rows.mean(0).tolist(),
                             seconds=perf_counter()-clock)
        print(mode,np.round(rows.mean(0),5),work,flush=True)
    menu=np.stack(all_hits)
    tickets=mix.propose(tab,menu)
    means,lo,hi=mix.certify(tab,menu,tickets)
    estimates["blend"]=dict(tickets=tickets,mean=list(map(float,means)),
                            rows=tab.grade(np.array(tickets)@menu/mix.GRID).tolist(),
                            lower=str(lo),upper=str(hi))
    best=max((sum(mix.certify(tab,menu[[i]],[mix.GRID])[0])/3) for i in range(len(menu)))
    gates=dict(tight=hi-lo<1e-7,small=hi-best<.005,
               transfer=estimates["stars"]["rows"][2][0]>.50,
               trade=estimates["review"]["mean"][2]>estimates["exhaustive"]["mean"][2])
    print(tickets,"best",float(best),"blend",float(lo),float(hi),gates,flush=True)
    return dict(key=KEY,n=N,t=T,tape=TAPE,order=METHODS,results=estimates,
                reps=tab.representatives.tolist(),size=tab.size.tolist(),
                gates=gates,hashes=sources(),seconds=perf_counter()-start)


def exercise(method,targets,tapes):
    if method in o.sweep.d.METHODS:
        tr=o.sweep.d.run(N,targets,tapes,T,method)[0]
    else:
        w,col=o.sweep.fixed(method)
        tr=u.run(N,targets,tapes,T,w,products=col)
    return tr.audit(N,targets),int(tr.calls.sum()),s.digest(targets,tr.probes,tr.answer)


def check():
    f=json.loads(FORECAST.read_bytes())
    if f["hashes"]!=sources() or f["order"]!=list(METHODS) or f["tape"]!=TAPE:
        raise ValueError("forecast changed")
    start=perf_counter()
    b=PER*s.TRIES
    x=np.array(f["results"]["blend"]["tickets"]).cumsum()
    records={}
    radius=sqrt(log(2*3*(1+len(METHODS))/.01)/(2*PER*4))
    for panel in ("rotate","fresh"):
        out={m:[] for m in [*METHODS,"blend"]}
        for k in s.SIZES:
            h=u.tasks(KEY+1,N,k,PER).repeat(s.TRIES)
            if panel=="rotate":
                rng=np.random.default_rng(u.seed(KEY+1,k,"rotate"))
                h=o.relabel(N,h,rng.permuted(np.tile(np.arange(N),(b,1)),axis=1))
                a=np.full(b,TAPE,np.uint64)
            else:
                a=u.tape((KEY+1,k),b)
            rng=np.random.default_rng(u.seed(KEY+1,k,"strategy"))
            choices=np.searchsorted(x,rng.integers(mix.GRID,size=b),side="right")
            selected=np.zeros(b,bool)
            for i,method in enumerate(METHODS):
                hits,calls,digest=exercise(method,h,a)
                out[method].append(dict(**s.rates(hits.reshape(PER,-1)),calls=calls,digest=digest))
                selected[choices==i]=hits[choices==i]
            out["blend"].append(s.rates(selected.reshape(PER,-1)))
        records[panel]={}
        for name,rows in out.items():
            avg=s.mean(rows)
            delta=avg-np.array(f["results"][name]["mean"])
            records[panel][name]=dict(rows=rows,mean=avg.tolist(),delta=delta.tolist())
            print(panel,name,np.round(avg,5),np.round(delta,5),flush=True)
    errors={p:max(abs(x) for m in v.values() for x in m["delta"]) for p,v in records.items()}
    gates=dict(calibration=errors["rotate"]<=radius,transfer=errors["fresh"]<.015)
    print(errors,gates)
    return dict(key=KEY+1,forecast_sha256=sha256(FORECAST.read_bytes()).hexdigest(),per=PER,
                panels=records,errors=errors,simultaneous_radius=radius,gates=gates,seconds=perf_counter()-start)


if __name__=="__main__":
    path,run={"forecast":(FORECAST,forecast),"check":(CHECK,check)}[argv[1]]
    if path.exists():
        raise FileExistsError(path)
    result=run()
    with path.open("x") as f:
        print(json.dumps(result,separators=(",",":"),allow_nan=False),file=f)
