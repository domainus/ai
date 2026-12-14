"""Public checks for delayed credit in 43C."""

import json
from multiprocessing import get_context
from time import perf_counter

import numpy as np

from . import carryword as h, forge as f, rewrite_credit as c
from .domain import HERE


KEY=9204
OUT=HERE/f"carryword-{KEY}.json"


def panel(g,n,length,walk):
    start=perf_counter()
    b=f.r.initial(g,n)
    p=f.full(g,n)[len(b):]
    words=f.w.programs(KEY,g,n,length,96,walk)
    z=c.measure(g,b,words,p)
    days,out=c.expose(g,b,words,p)
    small,_,_,_=f.r.profile(g,b,words,p)
    large,hits=f.r.reduce(g,b+p,words)
    if not (out==large and z.lengths.tolist()==[[len(x),len(y)] for x,y in zip(small,large)]
            and np.array_equal(z.events[1],hits[len(b):])):
        raise ArithmeticError("disagreement between reducers")
    touched=tuple(rule for rule,k in zip(p,hits[len(b):]) if k)
    if f.r.reduce(g,b+touched,words)[0]!=out:
        raise ArithmeticError("full trace replay")
    for x,u,v in zip(words,small,large):
        if not f.r.matrix(x,n,g)==f.r.matrix(u,n,g)==f.r.matrix(v,n,g):
            raise ArithmeticError("incorrect circuit")
    final=sum(map(len,large))
    return dict(table=len(p),programs=len(words),lengths=z.lengths.sum(0).tolist(),
                touched=len(touched),events=z.events.sum(1).tolist(),waves=days,
                unseen=z.unseen.sum(0).tolist(),neutral=z.neutral.sum(0).tolist(),
                worse=int((z.lengths[:,1]>z.lengths[:,0]).sum()),
                missed=days[1]["length"]-final if len(days)>1 else 0,
                negative=z.gain.clip(None,0).sum(1).tolist(),
                steps=z.replay_steps.sum(0).tolist(),seconds=perf_counter()-start)


def check_tapes():
    cases=[h.case(2,[i,(i+1)%16,(i+3)%16,(i+6)%16,(i+7)%16,(i+9)%16],reward=reward)
           for i in range(16) for reward in (True,False)]
    n=cases[0][0]
    x=[u for _,u,v in cases]
    reports={}
    for label,bank in (("base",f.r.initial("ab",n)),("tiles",f.r.initial("ab",n)+h.TILES),
                       ("table",f.full("ab",n))):
        out=f.r.reduce("ab",bank,x)[0]
        if any(f.r.matrix(a,n,"ab")!=f.r.matrix(b,n,"ab") for a,b in zip(x,out)):
            raise ArithmeticError("bad tape")
        reports[label]=np.array(list(map(len,out))).reshape(-1,2).sum(0).tolist()
    return reports


def run():
    start=perf_counter()
    issues=h.compatibility()
    rows={}
    jobs=[(g,n,t,w) for g in f.SOURCE+f.TARGET for n,t,w in [(13,288,False),(19,480,True)]]
    with get_context("spawn").Pool(5) as pool:
        records=pool.starmap(panel,jobs)
    for walk in (False,True):
        group={g:row for (g,_,_,w),row in zip(jobs,records) if walk==w}
        total=lambda key,j:sum(a[key][j] for a in group.values())
        extra=total("lengths",0)-total("lengths",1)
        hidden=total("unseen",0)/total("events",1)
        left=sum(a["missed"] for a in group.values())/extra
        rows["walk" if walk else "uniform"]=dict(rows=group,savings=extra,invisible=hidden,
            residual=left,unseen_credit=total("unseen",1),neutral_credit=total("neutral",1))
    checks=dict(invisible=rows["walk"]["invisible"]>.5,
                residual=all(a["residual"]<.25 for a in rows.values()))
    return dict(key=KEY,windows=issues,panels=rows,checks=checks,tapes=check_tapes(),
                invalid=0,seconds=perf_counter()-start)


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    result=run()
    with OUT.open("x") as file:
        print(json.dumps(result,separators=(",",":"),sort_keys=True,allow_nan=False),file=file)
    print(result["checks"],result["tapes"],round(result["seconds"],2))
