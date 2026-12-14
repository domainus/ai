"""Fixed-policy falsification and six adaptive generations of gradient recipes."""

import json
from time import perf_counter

import numpy as np
import torch

from . import factor_evolve as e, factor_lora as lm, factor_search as s
from . import factor_credit as c, factor_panel as ev
from .domain import HERE
from .factor_risk import Panel, unit, moments

FROZEN, TEST, META, RESET, DEPLOY = 9246,9247,9248,9249,9250
OUT = HERE/f"factor-credit-{DEPLOY}.json"
COUNT=24
WIDTHS=ev.WIDTHS


def stationary(z):
    mats=[]
    work=[]
    for key in (FROZEN,TEST):
        x,stats=c.collect(z,key,4096,e.TRIES)
        mats.append(Panel(*moments(x,e.BATCH)))
        work.append(stats)
    op,values=mats[0].operator()
    path=[e.INITIAL]
    for _ in range(e.DEPTH):
        path.append(unit(op@path[-1]))
    return dict(a=[p.a.tolist() for p in mats],f=[p.f.tolist() for p in mats],
                work=work,spectrum=values.tolist(),path=np.stack(path).tolist(),
                test=[mats[1].assess(w,e.INITIAL) for w in path],
                fixed={k:mats[1].assess(w,e.INITIAL) for k,w in c.BASIS.items()}),mats[1]


def build(head):
    rules={}
    traces={}
    for name in e.HISTORY:
        path,track,alts=e.evolution(head,META,name)
        traces[name]=track
        if name=="live":
            rules.update({f"g{i}":v for i,v in enumerate(path)})
        else:
            rules[name]=path[-1]
        if name in ("passive","fixed","live"):
            rules.update({name+"_"+k:v for k,v in alts.items()})
        print("built",name,round(sum(x["elapsed"] for x in track),2))
    return rules,traces


def verdict(rows):
    def rate(name):
        return np.asarray(rows[name]["mean"])
    live=rate("g6")
    controls=[k for k in rows if not k.startswith("g") and k not in ("blend_g6","fast_live")]
    controls.extend(("g0","g1"))
    upper=np.max([rate(k) for k in controls],axis=0)
    x=[float(rate(f"g{j}")[0]) for j in range(7)]
    records=[j for j in range(1,7) if x[j]>=max(x[:j])+.005]
    return dict(records=records,growth=len(records)>=3 and any(j>=5 for j in records),
                win=bool((live-upper>=np.array([.02,.01,0])).all()),
                frontier=rows["g6"]["star"][0]>max(rows[k]["star"][0] for k in controls),
                length=rows["g6"]["excess"]<min(rows[k]["excess"] for k in controls),
                safety=all(x["replayed"]==COUNT*len(WIDTHS)*ev.ATTEMPTS for x in rows.values()))


def pupils(head,rules):
    policies=dict(start=head.base.numpy(),best1=96*s.local("average"),
                  best16=24*s.local("scarce"),both=24*s.local("both"))
    records={}
    def add(name,w,**options):
        z,_,rec=e.student(head,RESET,w,**options)
        policies[name]=z
        records[name]=rec
    for name,w in rules.items():
        add(name,w)
    for name in ("early","reject","late","best"):
        add(name,c.BASIS[name])
    for name in ("duel","null"):
        add(name,np.ones(1),control=name)
    for name in ("reward","early","reject"):
        w=c.BASIS[name]
        add("fast_"+name,w,rate=.0012)
        add("long_"+name,w,steps=(e.DEPTH+1)*e.STEPS)
    add("fast_live",rules["g6"],rate=.0012)
    for k in ("early","g0","g6","passive","anchor"):
        add("blend_"+k,rules[k] if k in rules else c.BASIS[k],start="blend")
    return policies,records


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    s.native()
    head=lm.Head()
    tic=perf_counter()
    frozen,panel=stationary(head.base.numpy())
    print("initial",frozen["test"])
    rules,traces=build(head)
    policies,pupils_log=pupils(head,rules)
    stats={k:panel.assess(w,e.INITIAL) for k,w in rules.items()}
    print("pupils ready",len(policies),round(perf_counter()-tic,2))
    refs=ev.generate(DEPLOY,COUNT,widths=WIDTHS)
    scores={}
    for name,table in policies.items():
        row=ev.evaluate(table,DEPLOY,COUNT,refs,widths=WIDTHS)
        scores[name]=row
        print(name,np.round(100*np.array(row["mean"]),2),row["star"],round(row["excess"],3))
    decision=verdict(scores)
    print(decision)
    data=dict(keys=[FROZEN,TEST,META,RESET,DEPLOY],model=head.meta,
              frozen=frozen,risk=stats,source=traces,reset=pupils_log,
              rules={k:v.tolist() for k,v in rules.items()},reference=refs,
              policies={k:v.tolist() for k,v in policies.items()},scores=scores,
              screen=decision,elapsed=perf_counter()-tic)
    with OUT.open("x") as out:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=out)


if __name__=="__main__":
    main()
