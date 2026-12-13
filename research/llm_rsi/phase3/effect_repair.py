"""Repair only the recipient workshop size in 34D. Original files remain reproducible."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import effect_reset as r, effect_panel as school, tutor_effect as fx
from .domain import HERE, seed

PATHS={m:HERE/f"effect-40-{m}-{r.KEY}.json" for m in r.fit.LEVELS}


def recipient(i,mode,donor,n=40,cost=16):
    k=seed("recipient",r.KEY,i)
    order=np.random.default_rng(seed(k,"coordinates")).permutation(48)
    book=fx.source("exam")[order]
    variants=fx.interventions(seed(k,"variants"),1,48,12,school.starting(k,48,12))[0]
    key=seed(k,"assign")
    s=r.sql.shop(seed(key,"queries"),n,6,cost,16)
    ws=school.portfolio(s,book,seed(key,"assignments"),mode)
    y=ws.rate(variants)
    return school.School(fx.run(variants[None],y[None],donor)[0],variants,y,12),book,s


def measure(mode,prior,menu):
    donor=np.vstack([fx.source("builder"),fx.rules()])
    runs=[]
    traces=[]
    for i in range(r.COUNT):
        student,book,s=recipient(i,mode,donor)
        if (s.n,s.cost,len(s.start))!=(40,16,16) or not (np.bitwise_count(s.practice)==6).all():
            raise ArithmeticError("recipient contract")
        revised=np.vstack([student.revise(menu),student.x[:1]])
        if not (revised.sum(1)==12).all():
            raise ArithmeticError("recipient cost")
        traces.append(dict(streams=s.n,cost=s.cost,installations=len(s.start),
                           scores=student.y.tolist(),edits=[r.fit.agenda(w) for w in revised]))
        for k in r.LADDER:
            cases,key,h,d=r.installation(i,k)
            ws=school.portfolio(cases,book,seed(key,"try"),mode)
            chosen=ws.apply(revised)
            hits,m=r.observations(cases,h,d,chosen,mode)
            z=seed("replay",key,mode,"recipient")
            a,t,j=z%len(revised),(z//len(revised))%r.TRIES,z%32
            if r.check.execute(cases,chosen[a,t],h,d[t],cases.client[t,j],z)!=hits[a,t,j]:
                raise ArithmeticError("SQLite mismatch")
            runs.append((hits.sum(1),m))
    totals,stats=[np.stack(col,axis=1) for col in zip(*runs,strict=True)]
    counts=totals.reshape(len(totals),r.COUNT,len(r.LADDER),32).swapaxes(1,2)
    rows=[dict(hits="".join("0123456789abcdefg"[x] for x in arr.flat),
               practice=a,forecast=b,certified=c)
          for arr,(a,b,c) in zip(counts,stats.mean(1),strict=True)]
    if rows[-1]!=prior["records"]["recipient"][-1]:
        raise ArithmeticError("unedited control drift")
    return dict(traces=traces,lookup=prior["lookup"],records=dict(recipient=rows))


def main():
    if any(p.exists() for p in PATHS.values()):
        raise FileExistsError("correction already run")
    lock=json.loads(r.fit.LOCK.read_bytes())
    for mode,path in PATHS.items():
        original=r.PATHS[mode]
        prior=json.loads(original.read_bytes())
        for files in (prior["hashes"],lock["hashes"]):
            if any(sha256((HERE/f).read_bytes()).hexdigest()!=v for f,v in files.items()):
                raise ValueError("source drift")
        refs,menu=r.programs(lock["trajectories"][mode])
        if refs!=prior["lookup"] or [r.fit.agenda(v) for v in menu]!=prior["programs"]:
            raise ValueError("frozen donors")
        start=perf_counter()
        output=measure(mode,prior,menu)
        paths=(original,HERE/"effect_repair.py",HERE/"EFFECT_REPAIR.md")
        output.update(mode=mode,seconds=perf_counter()-start,
                      hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in paths})
        with path.open("x") as f:
            print(json.dumps(output,separators=(",",":"),allow_nan=False),file=f)
        print(mode,output["seconds"],flush=True)


if __name__=="__main__":
    main()
