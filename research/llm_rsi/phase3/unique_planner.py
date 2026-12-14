"""One fixed planner, its recursive imitation, and the simultaneous-control obstruction."""

from fractions import Fraction as Q
from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import unique_value as v

N,T,KEY=11,22,9104
TAPE=v.u.seed("nested",KEY)
RANGE=(3,4,5,6)
OUT=v.u.HERE/f"unique-planner-{KEY}.json"


def exact_rate(tab,hits,r):
    weight=v.o.sweep.s.SIZES
    return sum(Q(int(m),4*comb(55,int(k)))*(1-(1-Q(int(x),int(m)))**r)
               for m,x,k in zip(tab.size,hits,tab.rungs(),strict=True) if k in weight)


def upper(s):
    m3,m4,m5,m6=[comb(55,k) for k in RANGE]
    y=Q((1<<T)-m3-m4-m5*(4*s-2),m6-m5)
    if not 0<=y<=1:
        raise ValueError("bound outside region")
    return y,1-(1-y)**16/4


def series():
    p="start"
    rows=[]
    for i in range(7):
        old=p
        p=v.solve(N,T,policy=old)
        rows.append(dict(root=p.root,work=p.work,changes=int((p.choices!=old.choices).sum()) if i else 0,
                         first=int(p.choices[-1,0,-1,0]),sha256=sha256(p.value.tobytes()).hexdigest()))
    return rows,p


def main():
    start=perf_counter()
    data=v.u.HERE/"unique-orbits-9101.json"
    ref=json.loads(data.read_bytes())
    tab=v.o.orbits(N)
    if ref["reps"]!=tab.representatives.tolist() or ref["size"]!=tab.size.tolist():
        raise ValueError("different orbits")
    r16=exact_rate(tab,ref["results"]["review"]["hits"],16)
    rows,p=series()
    opt=v.solve(N,T)
    denom=sum(comb(55,k)*p.weights[k] for k in RANGE)
    print("nested",opt.root,denom,[a["root"] for a in rows],flush=True)
    hits,work=opt.count(TAPE)
    scores=tab.grade(hits)
    one=exact_rate(tab,hits,1)
    hard=Q(opt.root,denom)
    if one>hard:
        raise ArithmeticError("above nested upper bound")
    bar=Q(695,1000)
    y,tail=upper(bar)
    gates=dict(head=one>bar,tail=tail<r16,margin=one>hard-Q(2,100))
    print(scores,scores.mean(0),float(tail),float(r16),gates,flush=True)
    names=["UNIQUE_VALUE.md","unique_value.py","unique_value.cpp","unique_planner.py","unique.py",
           "unique.cpp","unique_split.cpp","unique_orbit.py","unique_orbit.cpp",data.name]
    return dict(key=KEY,tape=TAPE,series=rows,root=opt.root,weight=p.weights,denominator=denom,
                one=str(one),full_work=opt.work,review16=str(r16),threshold=str(bar),p6=str(y),
                ceiling16=str(tail),gates=gates,branches=int(work[0]),leaves=int(work[1]),
                histogram=hits.tolist(),rows=scores.tolist(),mean=scores.mean(0).tolist(),
                seconds=perf_counter()-start,hashes={s:sha256((v.u.HERE/s).read_bytes()).hexdigest() for s in names})


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    result=main()
    with OUT.open("x") as f:
        print(json.dumps(result,allow_nan=False,separators=(",",":")),file=f)
