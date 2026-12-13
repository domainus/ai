"""Deploy the frozen procedures directly and on independently initialized optimizers."""

from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import breed_reset as check, breed_sql as sql, effect_fit as fit, effect_panel as school
from . import tutor_effect as fx
from .domain import HERE, seed

KEY=9033
LADDER=tuple(range(2,10))
COUNT=16
TRIES=16
JOBS=("planner","recipient")
PATHS={m:HERE/f"effect-{m}-{KEY}.json" for m in fit.LEVELS}


def programs(studies):
    """Share computations only when both input and procedure are identical."""
    index={}
    references={}
    for key,s in studies.items():
        references[key]={}
        for o in fit.JOBS:
            end=s["steps"][-1][o]
            roles={"g0":s["initial"],**{n:end[n]["program"] for n in fit.ARMS[1:]}}
            for g,r in enumerate(s["steps"],1):
                roles[f"g{g}"]=r[o]["live"]["program"]
                if g>=3:
                    for name in fit.SWAPS:
                        roles[name+str(g)]=r[o][name]["program"]
            refs={k:index.setdefault(tuple(v),len(index)) for k,v in roles.items()}
            references[key][o]=refs
    menu=np.zeros((len(index)+len(fx.HAND),48+len(fx.HAND)),bool)
    for ids,i in index.items():
        if len(ids)!=8 or len(set(ids))!=8 or not 0<=min(ids)<=max(ids)<48:
            raise ValueError("invalid donor")
        menu[i,list(ids)]=True
    for i,n in enumerate(fx.HAND):
        menu[len(index)+i,48+i]=True
        for s in references.values():
            for ref in s.values():
                ref["fixed_"+n]=len(index)+i
    return references,menu


def installation(i,k):
    key=seed(KEY,"report",i,k)
    s=sql.shop(key,48,k,20,TRIES)
    s=replace(s,practice=np.repeat(s.practice[:1],TRIES,0),client=np.repeat(s.client[:1],TRIES,0))
    rng=np.random.default_rng(seed(key,"bits"))
    hidden=sql.mask(rng.integers(0,2,48,dtype=np.uint8))
    default=sql.mask(rng.integers(0,2,(TRIES,48),dtype=np.uint8))
    return s,key,hidden,default


def observations(s,hidden,default,choices,mode):
    if not (np.bitwise_count(choices)==s.cost).all():
        raise ValueError("cost")
    missing=s.client[None]&~choices[...,None]
    success=(missing&(hidden^default)[None,:,None])==0
    if (~success&(missing==0)).any():
        raise ArithmeticError("broken certificate")
    p=np.ldexp(1.,-np.bitwise_count(missing).astype(np.int16))
    used=sql.rate(choices[...,None],s.practice,s.fit_errors if mode=="blind" else None)
    return success,np.stack([used.mean((1,2)),p.mean((1,2)),(missing==0).mean((1,2))],axis=1)


def measure(studies,mode):
    references,menu=programs(studies)
    donor=np.vstack([fx.source("builder"),fx.rules()])
    exam=fx.source("exam")
    parts=[]
    paths={k:[] for k in JOBS}
    for i in range(COUNT):
        pupil,book=school.student(seed("recipient",KEY,i),exam,48,12,16,6,donor,mode)
        revised=np.vstack([pupil.revise(menu),pupil.x[:1]])
        if not (revised.sum(1)==12).all():
            raise ArithmeticError("recipient")
        parts.append([fit.agenda(m) for m in revised])
        for k in LADDER:
            s,key,h,d=installation(i,k)
            joint=school.portfolio(s,np.vstack([donor,book]),seed(key,"try"),mode)
            scores=joint.scores
            for job,x,v in [("planner",menu,scores[:,:len(donor)]),
                            ("recipient",revised,scores[:,len(donor):])]:
                chosen=replace(joint,scores=v).apply(x)
                outcome,metrics=observations(s,h,d,chosen,mode)
                z=seed("replay",key,mode,job)
                a,t,j=z%len(x),(z//len(x))%TRIES,z%32
                if check.execute(s,chosen[a,t],h,d[t],s.client[t,j],z)!=outcome[a,t,j]:
                    raise ArithmeticError("live database mismatch")
                paths[job].append((outcome.sum(1),metrics))
    result={}
    for job,pieces in paths.items():
        totals,stats=[np.stack(col,axis=1) for col in zip(*pieces,strict=True)]
        digits=totals.reshape(len(totals),COUNT,len(LADDER),32).swapaxes(1,2)
        result[job]=[dict(hits="".join("0123456789abcdefg"[x] for x in flat.flat),
                          practice=a,forecast=b,certified=c)
                     for flat,(a,b,c) in zip(digits,stats.mean(1),strict=True)]
    return dict(lookup=references,programs=[fit.agenda(v) for v in menu],
                recipients=parts,records=result)


def main():
    data=json.loads(fit.LOCK.read_bytes())
    if not all(sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in data["hashes"].items()):
        raise ValueError("training source drift")
    if any(p.exists() for p in PATHS.values()):
        raise FileExistsError("reset occupied")
    paths=[fit.LOCK,HERE/"breed_reset.py",HERE/"reporting.py",HERE/"effect_reset.py",
           HERE/"effect_score.py"]
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in paths}
    for mode,path in PATHS.items():
        t=perf_counter()
        result=measure(data["trajectories"][mode],mode)
        result.update(hashes=hashes,mode=mode,seconds=perf_counter()-t)
        with path.open("x") as f:
            print(json.dumps(result,separators=(",",":"),allow_nan=False),file=f)
        print(mode,len(result["programs"]),result["seconds"],flush=True)


if __name__=="__main__":
    main()
