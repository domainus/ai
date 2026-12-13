"""Transfer a frozen editor to a stranger. Count exact public report outcomes."""

from hashlib import sha256
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from . import breed_reset as check, breed_sql as sql, write_fit as f
from .domain import HERE, seed

KEY=9053
LADDER=tuple(range(3,11))
COUNT,TRIES=12,16
OUT={z:HERE/f"write-{z}-{KEY}.json" for z in f.MODES}
ROLES=("direct","recipient")


def teachers(run):
    names={"g0":run[0]["live"]["start"]}
    for i,line in enumerate(run,1):
        names[f"g{i}"]=line["live"]["end"]
        if i>=3:
            names.update({h+str(i):line[h]["end"] for h in f.INTERVENTIONS})
    names.update({a:run[-1][a]["end"] for a in f.ARMS[1:]})
    index={}
    lookup={k:index.setdefault(w,len(index)) for k,w in names.items()}
    rules=list(f.r.activate(np.stack([f.decode(s) for s in index]),f.r.load("live")))
    for sig in "CR":
        lookup["fixed_"+sig]=len(rules)
        rules.append(f.r.hand(sig))
    return lookup,np.stack(rules)


def task(key,plans,mode):
    bank=f.w.school(seed(key,"public"),64,LADDER,TRIES)
    data={}
    for name,programs in plans.items():
        targets=[]
        for a in range(0,len(programs),4):
            words=f.w.planners(programs[a:a+4],bank,mode)
            exact=bank.score(words,"blind")
            score=bank.score(words,mode)
            hits=((sql.mask(words)^bank.policy[:,None])[...,None]&bank.clients[:,None])==0
            if not np.array_equal(hits.mean(2),bank.score(words,"blind",True)):
                raise AssertionError("packed check")
            z=seed(key,"replay",name,a,mode)
            i,j,t=z%len(hits),(z//len(hits))%hits.shape[1],(z//65536)%32
            ok=check.execute(SimpleNamespace(n=64),np.uint64(0),bank.policy[i],
                             sql.mask(words[i,j]),bank.clients[i,t],z)
            if ok!=hits[i,j,t]:
                raise ArithmeticError("SQLite")
            cells=hits.reshape(len(LADDER),TRIES,hits.shape[1],32).sum(1)
            for k in range(hits.shape[1]):
                targets.append(dict(hits="".join("0123456789abcdefg"[d] for d in cells[:,k].flat),
                                    practice=float(exact[:,k].mean()),feedback=float(score[:,k].mean())))
        data[name]=targets
    return data


def reset(key,teachers,mode):
    rng=np.random.default_rng(seed(key,"language"))
    order=rng.permutation(64)
    book=f.r.load("recipient")[order]
    t=f.r.tape(seed(key,"new"),1,64)
    bank=f.w.school(seed(key,"practice"),56,f.FIT)
    jury=f.w.school(seed(key,"jury"),56,f.FIT)
    edits=[]
    for teacher in teachers:
        offer,x,y=f.challenge(teacher,t.initial[0],t.noise,bank,book,mode)
        edits.append(f.record(t.initial[0],offer,x,y,jury,book,mode))
    words=[q["end"] for q in edits]+[f.encode(t.initial[0])]
    index={}
    lookup=[index.setdefault(q,len(index)) for q in words]
    students=f.r.activate(np.stack([f.decode(a) for a in index]),book)
    return students,dict(edits=edits,lookup=lookup,order=order.tolist())


def measure(run,mode,trial_key=KEY,count=COUNT):
    t=perf_counter()
    lookup,programs=teachers(run)
    records=[]
    for i in range(count):
        key=seed(trial_key,"recipient",i)
        students,rec=reset(key,programs,mode)
        rec["scores"]=task(key,dict(direct=programs,recipient=students),mode)
        records.append(rec)
        print(mode,i+1,len(programs),len(students),round(perf_counter()-t,2),flush=True)
    return dict(key=trial_key,mode=mode,records=records,lookup=lookup,seconds=perf_counter()-t)


def main():
    data=json.loads(f.OUT.read_bytes())
    if any(sha256((HERE/k).read_bytes()).hexdigest()!=v for k,v in data["hashes"].items()):
        raise ValueError("training drift")
    if any(path.exists() for path in OUT.values()):
        raise FileExistsError("occupied")
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in
            (f.OUT,HERE/"write_reset.py",HERE/"write_read.py",HERE/"reporting.py",HERE/"breed_reset.py")}
    for mode,path in OUT.items():
        rec=measure(data["runs"][mode],mode)
        rec["hashes"]=hashes
        with path.open("x") as stream:
            print(json.dumps(rec,allow_nan=False,separators=(",",":")),file=stream)


if __name__=="__main__":
    main()
