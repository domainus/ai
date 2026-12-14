"""Fresh six-port transfers. The full slate is a function of training only."""

from hashlib import sha256
import json
import time

import numpy as np

from . import stream_promote as pr
from . import stream_school as sc
from .domain import HERE
from .stream_posterior_trial import rates,summary

RUNG=(7,9,11,13,15)
STEPS=(3,5,6)
STATIC=("E","J","EJ","A","TU","FL","RB")
CONTROL=("g0","g1","flat","zero","fixed","random",*STATIC)
N=48
T=16
OUT=HERE/"stream-handoff-9281.json"


def restore(record):
    if record["sources"]!=pr.digest(pr.SOURCES):
        raise ValueError("source changed")
    menu,null=pr.menus()
    books={}
    for grade in pr.GRADES:
        out={"g0":pr.ZERO,**{m:(m,)*sc.ROUNDS for m in STATIC}}
        for arm in pr.ARMS:
            book=pr.ZERO
            best=-1
            path=record["histories"][grade][arm]
            for g,(j,act) in enumerate(zip(reversed(range(sc.ROUNDS)),path,strict=True),1):
                row=(null if arm=="random" else menu)[j]
                ballot=[record["scores"][str(k)] for k in act["ballot"]]
                if [tuple(r["book"]) for r in ballot]!=[pr.trial(arm,book,j,l) for l in row]:
                    raise ValueError("ballot")
                won=pr.select(ballot,arm,grade,best)
                if won>=0:
                    best=ballot[won][grade]
                    book=pr.update(arm,book,j,row,won)
                if (act["slot"],act["winner"],act["value"],tuple(act["book"]))!=(j,won,best,book):
                    raise ValueError("award")
                if arm=="live":
                    out[f"g{g}"]=book
            if arm!="live":
                out[arm]=book
        for g in STEPS:
            j=sc.ROUNDS-g
            live=out[f"g{g}"]
            for kind in ("zero","fixed"):
                out[f"{kind}{g}"]=live[:j]+(out[kind][j],)+live[j+1:]
            for kind,line in (("new",live[j]),("old",out["zero"][j])):
                out[f"{kind}{g}"]=("E",)*j+(line,)+("E",)*(g-1)
        books[grade]=out
    return books


def errors(pred,hit):
    return dict(gap=float(np.mean(pred-hit)),false_yes=int(np.sum(pred*(1-hit))),
                false_no=int(np.sum(hit*(1-pred))))


def evaluate(room,book):
    t=time.perf_counter()
    x,a=sc.study(room,9281,T,[pr.program(l) for l in book])
    elapsed=time.perf_counter()-t
    sc.check(room,x,a)
    fit,pred,hit=x[:,:,-18:].reshape(len(room),T,3,6).transpose(2,0,1,3)
    sample=hit.transpose(0,2,1).reshape(-1,T)
    return dict(rates=rates(sample),hits=sample.sum(1).tolist(),
                check=errors(pred,hit),fitted=errors(fit,hit),
                bits=float(x[:,:,17].mean()/1000),known=float(x[:,:,16].mean()),
                seconds=round(elapsed,5),nodes=int(x[:,:,18].sum()),
                replay=int(sample.size),sha256=sha256(x.tobytes()+a.tobytes()).hexdigest())


def screen(m):
    live=np.array([m[f"g{g}"]["pooled"] for g in range(7)])
    base=np.array([m[k]["pooled"] for k in CONTROL])
    delta=np.diff(live[:,0])
    swaps=[float(live[g,0]-m[f"zero{g}"]["pooled"][0]) for g in STEPS]
    tests=dict(growth=bool((delta>=.005).sum()>=3 and max(delta[-2:])>=.005),
               margin=bool((live[-1,:2]>=base[:,:2].max(0)+.02).all()),
               frontier=m["g6"]["star"][0]>max(m[k]["star"][0] for k in CONTROL),
               retain=bool(live[-1,2]>=live[0,2]),swaps=sum(x>=.005 for x in swaps)>=2,
               calibrated=abs(m["g6"]["check"])<=.03)
    return dict(tests=tests,passed=all(tests.values()),swaps=swaps,
                isolated=[m[f"new{g}"]["pooled"][0]-m[f"old{g}"]["pooled"][0] for g in STEPS])


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    books=restore(json.loads(pr.OUT.read_bytes()))
    order=list(dict.fromkeys(q for entry in books.values() for q in entry.values()))
    sc.native()
    raw={}
    stats={}
    for d in RUNG:
        room=sc.s.panel(9280,d,N)
        raw[d]={str(i):evaluate(room,q) for i,q in enumerate(order)}
        print(d,len(order),sum(a["seconds"] for a in raw[d].values()),flush=True)
    by_book=summary(raw)
    for grade,entry in books.items():
        m={}
        for name,q in entry.items():
            i=str(order.index(q))
            m[name]=dict(index=i,**by_book[i],**{c:float(np.mean(
                [raw[d][i][c]["gap"] for d in RUNG])) for c in ("check","fitted")})
        stats[grade]=dict(summary=m,gate=screen(m))
        print(grade,stats[grade]["gate"],flush=True)
    result=dict(keys=[9280,9281],sources=pr.digest([pr.OUT.name,"stream_handoff.py",
                "stream_posterior_trial.py"]),stats=stats,raw=raw,programs=order)
    report=json.dumps(result,sort_keys=True,allow_nan=False)
    with OUT.open("x") as f:
        print(report,file=f)


if __name__=="__main__":
    run()
