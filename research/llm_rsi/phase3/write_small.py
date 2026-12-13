"""Can sparse edits of the same incoming program repair the public 34F result?"""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import write_fit as f, write_reset as q, write_read as read
from .domain import HERE,seed

KEY=9060
OUT=HERE/f"write-small-{KEY}.json"
CAPS=(1,4,8,16)


def prefixes(start,score,order):
    """Keep each nonzero disagreement at most once, preserve exact ties."""
    change=order[(score[order]!=0)&((score[order]>0)!=start[order])]
    masks=np.tile(start,(len(CAPS),1))
    for row,limit in zip(masks,CAPS,strict=True):
        row[change[:limit]]^=True
    return masks


def audit(rounds,mode):
    book=f.r.load("live")
    log=[]
    for g,line in enumerate(rounds,1):
        live=line["live"]
        start=f.decode(live["start"])
        current=f.r.activate(start,book)
        x=np.stack([f.decode(k) for k in live["trials"]])[None]
        y=np.array(live["scores"])[None]
        old=np.zeros((1,64))
        for i in range(0,49,f.r.WIDTH):
            old=f.r.decide(current[None],start[None],old,x[:,:i],y[:,:i])
        z=old[0]
        if f.encode(np.where(z==0,start,z>0))!=live["offer"]:
            raise ValueError("offer changed")
        rng=np.random.default_rng(seed(KEY,"order",g))
        perms=[np.argsort(-abs(z),kind="stable"),rng.permutation(64)]
        words=np.vstack([prefixes(start,z,k) for k in perms])
        jury=f.w.school(seed(f.KEY,"jury",g),52,f.FIT)
        scores=f.w.grade(f.r.activate(words,book),jury,mode)
        values=[]
        for w,s in zip(words,scores,strict=True):
            values.append(dict(offer=f.encode(w),tested=s,
                               end=f.encode(w) if s>live["initial"] else live["start"]))
        log.append(values)
    return log


def measure(log,rounds,mode,raw):
    """Only evaluate installed masks missing from the archived results."""
    known={"g0":rounds[0]["live"]["start"]}
    known.update({f"g{i}":row["live"]["end"] for i,row in enumerate(rounds,1)})
    refs={word:name for name,word in known.items()}
    extra={}
    for block in log:
        for row in block:
            if row["end"] not in refs:
                extra.setdefault(row["end"],len(extra))
    answers={}
    for role in q.ROLES:
        stats=read.stats(raw,role)
        answers[role]={word:stats[key]["p"] for word,key in refs.items()}
    if extra:
        teachers=f.r.activate(np.stack([f.decode(word) for word in extra]),f.r.load("live"))
        observations=[]
        for i in range(q.COUNT):
            key=seed(q.KEY,"recipient",i)
            students,rec=q.reset(key,teachers,mode)
            scores=q.task(key,dict(direct=teachers,recipient=students),mode)
            observations.append(dict(lookup=rec["lookup"],scores=scores))
        for role in q.ROLES:
            table=read.stats(dict(lookup=extra,records=observations),role)
            answers[role].update({k:table[k]["p"] for k in extra})
    return answers


def summarize(row,run):
    for role,lookup in row["p"].items():
        incoming=np.array([lookup[v["live"]["start"]] for v in run])
        original=np.array([lookup[v["live"]["end"]] for v in run])
        scored=np.array([[lookup[entry["end"]] for entry in block] for block in row["edits"]])
        kept=np.array([[entry["end"]!=v["live"]["start"] for entry in block]
                       for block,v in zip(row["edits"],run,strict=True)])
        print(role,"full step",100*(original-incoming).mean(0),"max @1",100*original[:,0].max())
        print("caps",CAPS,"ordered then shuffled","kept",kept.sum(0))
        print(np.round(100*(scored-incoming[:,None]).mean(0),3))
        print("best installed @1",100*scored[:,:,0].max())


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    t=perf_counter()
    src=json.loads(f.OUT.read_bytes())["runs"]
    checks={mode:audit(run,mode) for mode,run in src.items()}
    data={}
    for mode,path in q.OUT.items():
        print(mode,flush=True)
        log=checks[mode]
        results=measure(log,src[mode],mode,json.loads(path.read_bytes()))
        data[mode]=dict(edits=log,p=results)
        summarize(data[mode],src[mode])
    files=(f.OUT,*q.OUT.values(),HERE/"write_small.py")
    data["hashes"]={p.name:sha256(p.read_bytes()).hexdigest() for p in files}
    data["seconds"]=perf_counter()-t
    with OUT.open("x") as stream:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=stream)


if __name__=="__main__":
    main()
