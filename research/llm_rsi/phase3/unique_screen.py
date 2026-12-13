"""Public transfer test of Qwen-authored query scores and exact posterior ceilings."""

from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import unique as u,unique_law as law,unique_menu as menu

DEV=9092
CHECK=9093
SIZES=(3,4,5,6)
TRIES=16
OUT=u.HERE/"unique-public-9092-93.json"


def load(role="source"):
    artifact=json.loads(menu.OUT.read_bytes())
    if any(sha256((u.HERE/f).read_bytes()).hexdigest()!=h for f,h in artifact["hashes"].items()):
        raise ValueError("menu provenance")
    raw=[r for group in artifact["programs"][role] for r in group["raw"]]
    if len(raw)!=32:
        raise ValueError("menu size")
    return list(map(menu.parse,raw))


def columns(programs):
    return tuple(sorted({feature for policy in programs for _,feature in policy}))


def compile_rule(program,cols):
    coef=u.rule(len(cols),B=10)
    for v,pair in program:
        coef[u.D+cols.index(pair)]+=v
    return coef


def rates(hit):
    if hit.ndim!=2 or hit.shape[1]!=TRIES or hit.dtype!=bool:
        raise ValueError("attempts")
    hist=np.bincount(hit.sum(1),minlength=TRIES+1)
    return dict(hist=hist.tolist(),value=[1-sum(int(h)*comb(TRIES-i,k) for i,h in enumerate(hist))
                                         /(len(hit)*comb(TRIES,k)) for k in (1,4,16)])


def digest(*arrays):
    h=sha256()
    for a in arrays:
        h.update(str((a.shape,a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def measure(n,truth,trace):
    hit=trace.audit(n,truth)
    diff=np.bitwise_count(trace.answer^truth)
    return dict(**rates(hit.reshape(-1,TRIES)),wrong_edges=float(diff.mean()),
                forced=int((trace.known==truth).sum()),calls=int(trace.calls.sum()),
                digest=digest(truth,trace.probes,trace.answer,trace.known,trace.open))


def screen(key,n,t,b,rules,posterior=False):
    rows={name:[] for name in rules}
    for k in SIZES:
        h=u.tasks(key,n,k,b).repeat(TRIES)
        noise=u.tape((key,k),len(h))
        for name,(weights,cols,rate) in rules.items():
            tr=u.run(n,h,noise,t,weights,products=cols,rate=rate)
            r=measure(n,h,tr)
            if posterior:
                # One independent trajectory per installation for posterior diagnostics.
                keep=slice(None,None,TRIES)
                x=[law.conditional(n,k,q,a) for q,a in zip(tr.probes[keep],tr.answer[keep])]
                r.update(mean_posterior=np.mean(x,axis=0).tolist(),
                         successes=int((tr.answer[keep]==h[keep]).sum()),
                         exhaustive=law.limits(n,k,t))
            rows[name].append(r)
    return rows


def mean(rows):
    return np.mean([a["value"] for a in rows],axis=0)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start=perf_counter()
    base=(u.rule(B=1),(),.1)
    rules={"balance":base}
    rules.update({f"p{i}":(base[0],(),i/100) for i in (3,5,6,7,8,9,11,12,14,16,20)})
    for i,program in enumerate(load()):
        cols=columns([program])
        rules[f"lm{i}"]=(compile_rule(program,cols),cols,.1)
    rows=screen(DEV,10,20,32,rules)
    winner={p:max((a for a in rules if a.startswith(p)),key=lambda a:mean(rows[a])[0])
            for p in ("lm","p")}
    select=["balance",*winner.values()]
    print("dev",[(a,mean(rows[a])) for a in select],flush=True)
    monitor=screen(CHECK,11,22,1024,{a:rules[a] for a in select},True)
    for a in select:
        print(a,mean(monitor[a]),[(r["value"][0],r["mean_posterior"]) for r in monitor[a]])
    src=("UNIQUE.md","unique.cpp","unique.py","unique_menu.py","unique_law.py","unique_screen.py","unique_check.py",menu.OUT.name)
    hashes={s:sha256((u.HERE/s).read_bytes()).hexdigest() for s in src}
    data=dict(dev=rows,selection=winner,monitor=monitor,seconds=perf_counter()-start,hashes=hashes)
    with OUT.open("x") as out:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=out)


if __name__=="__main__":
    main()
