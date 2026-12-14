"""Public comparison of constructive and enumerated SQL experiments."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import unique_split as d, unique_screen as s

u=d.u
KEY=9100
PER=1024
N=11
T=22
OUT=u.HERE/f"unique-splits-{KEY}.json"


def fixed(mode):
    if mode=="balance":
        return u.rule(B=1),()
    if mode=="short":
        return u.rule(B=10,V=-3),()
    if mode!="review":
        raise ValueError(mode)
    row=s.menu.parse("-3VZ-1NZ+1SZ+1LZ|")
    terms=s.columns([row])
    return s.compile_rule(row,terms),terms


def sweep(mode):
    start=perf_counter()
    rows=[]
    for k in s.SIZES:
        truth=u.tasks(KEY,N,k,PER).repeat(s.TRIES)
        tape=u.tape((KEY,k),len(truth))
        if mode in d.METHODS:
            tr,info=d.run(N,truth,tape,T,mode)
        else:
            w,cols=fixed(mode)
            tr=u.run(N,truth,tape,T,w,products=cols)
            work=u.OFFERS*int(tr.calls.sum())
            info=dict(scored=work,slots=work)
        row=s.measure(N,truth,tr)
        row.update(info)
        rows.append(row)
    return dict(rows=rows,d=max([0]+[k for k,r in zip(s.SIZES,rows) if r["value"][0]>=.5]),
                mean=s.mean(rows).tolist(),gap=1-s.mean(rows)[0],
                calls=sum(r["calls"] for r in rows),scored=sum(r["scored"] for r in rows),
                slots=sum(r["slots"] for r in rows),seconds=perf_counter()-start)


def main():
    u.native()
    d.native()
    scores={}
    for mode in ("balance","short","review",*d.METHODS):
        scores[mode]=r=sweep(mode)
        print(mode,np.round(r["mean"],4),r["d"],round(r["seconds"],2),r["slots"],flush=True)
    def one(name):
        return scores[name]["mean"][0]
    def five(name):
        return scores[name]["rows"][2]["value"][0]
    gates=dict(external=five("exhaustive")>.5 and one("exhaustive")>one("balance")+.025,
               compact=min(one("short"),one("review"))>one("balance"),
               code=five("stars")>.5 and one("stars")>one("offered")+.025,
               cost=scores["stars"]["slots"]<scores["balance"]["slots"] and
                    one("stars")>=one("exhaustive")-.02)
    print(gates)
    files=["UNIQUE_SPLIT.md","unique_split.cpp","unique_split.py","unique_sweep.py","unique.py",
           "unique.cpp","unique_screen.py","unique_menu.py"]
    return dict(scores=scores,gates=gates,key=KEY,per=PER,n=N,t=T,
                hashes={f:sha256((u.HERE/f).read_bytes()).hexdigest() for f in files})


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    data=main()
    with OUT.open("x") as f:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f)
