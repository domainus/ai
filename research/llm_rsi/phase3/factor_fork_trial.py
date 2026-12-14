"""Compare forced alternatives to their exact completions. Public inputs only."""

import json
from time import perf_counter

import numpy as np

from . import factors as f, factor_bp as bp, factor_fork as fork
from . import factor_panel as ev, factor_search as s, factor_exact as x
from .domain import HERE

REUSED, TINY, NEW=9250,9252,9253
COUNT=24
OUT=HERE/f"factor-fork-{NEW}.json"


def crosscheck():
    """General integer programming with each choice explicitly fixed."""
    costs=[]
    for n in range(5,12):
        for i in range(8):
            j=f.sample(n,min(1.,64/(n*(n-1)//2)),[9251,"cross",i])
            t=fork.prepare(j,0,i)
            truth=[len(f.reference(j))]
            truth.extend(1+len(f.reference(h)) if h else 1 for h in t.residuals)
            got,_,_=x.solve(j,[-1,*t.first])
            if got.tolist()!=truth:
                raise ArithmeticError("integer programs disagree")
            costs.extend(truth)
    return dict(count=len(costs),sum=sum(costs))


def options():
    old=json.loads((HERE/f"factor-credit-{REUSED}.json").read_text())["policies"]
    return {**{k:np.array(old[k]) for k in ("start","long_reward","g6","best1",
                                             "best16","blend_early")},
            "bp":bp.Policy(), "bp_first":bp.Policy(ticks=0),
            "bp_one":bp.Policy(first=1), "bp_three":bp.Policy(ticks=3)}


def small(arms):
    tasks=list(fork.cases(TINY,1024))
    start=perf_counter()
    exact,nodes=fork.exact(tasks)
    result=dict(truth=exact.tolist(),calls=nodes,elapsed=perf_counter()-start,arms={})
    for name,arm in arms.items():
        start=perf_counter()
        run=bp.run if isinstance(arm,bp.Policy) else s.run
        costs,work=fork.proposals(tasks,arm,4,runner=run)
        if (costs<exact[:,None,:]).any():
            raise ArithmeticError("bad lower bound")
        best=costs.min(1)
        result["arms"][name]=dict(costs=costs.tolist(),work=work,elapsed=perf_counter()-start,
             once=fork.loss(costs[:,0],exact),best=fork.loss(best,exact),
             average=fork.loss(costs.mean(1),exact),
             exact_rate=float((costs==exact[:,None,:]).mean()))
        print("small",name,np.round([result["arms"][name][k]["error"]
                                     for k in ("once","best","average")],4))
    return result


def twice(job,table,count,key):
    """Each output gets the better of two independent compilations."""
    b=s.run(job,table,count*2,key)
    b.replay(job)
    v=np.arange(count)
    i=np.where(b.sizes[:count]<=b.sizes[count:],v,v+count)
    return s.Batch(b.words[i],b.sizes[i],None,b.info[:count]+b.info[count:])


def panel(key,arms):
    refs=(json.loads((HERE/f"factor-credit-{key}.json").read_text())["reference"]
          if key==REUSED else ev.generate(key,COUNT))
    if not all(f.verify(j,f.emit(j,ref),len(ref)+len(j.rows))
               for (j,_),ref in zip(ev.panel(key,COUNT),refs,strict=True)):
        raise ArithmeticError("reference")
    results={}
    for k,v in arms.items():
        run=bp.run if isinstance(v,bp.Policy) else s.run
        row=ev.evaluate(v,key,COUNT,refs,runner=run)
        results[k]=row
        print(key,k,np.round([*row["mean"],row["excess"],row["seconds"]],4),row["star"])
    for k in ("best16","blend_early"):
        results[k+"_two"]=ev.evaluate(arms[k],key,COUNT,refs,runner=twice)
    return dict(scores=results,reference=refs)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    s.native()
    bp.native()
    x.native()
    start=perf_counter()
    check=crosscheck()
    arms=options()
    data=dict(keys=[REUSED,TINY,NEW],crosscheck=check,
              settings={k:v._asdict() for k,v in arms.items() if isinstance(v,bp.Policy)},
              tiny=small(arms),reused=panel(REUSED,{"bp":arms["bp"],"best16":arms["best16"],
                                                   "blend_early":arms["blend_early"]}),
              public=panel(NEW,arms),seconds=perf_counter()-start)
    with OUT.open("x") as out:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=out)


if __name__=="__main__":
    main()
