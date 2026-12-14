"""Full-state extraction control on public event services."""

import json
import math
from random import Random
import time

from . import stream_peel as p
from .domain import HERE


def stages(rng,width,depth,roles=p.ROLES):
    out=[]
    for _ in range(depth):
        stage=list("AB")+rng.choices(roles,k=width-2)
        rng.shuffle(stage)
        out.append("".join(stage))
    return out


def first(t):
    codes=[]
    while len(t.rows)>1:
        got=next(p.alternatives(t),None)
        if got is None:
            return None
        code,t=got
        codes.append(code)
    return codes if t==p.f.identity(t.arity) else None


def record(rng,k,d,roles,n):
    elapsed=0
    hits=too_long=layouts=variants=states=0
    for _ in range(n):
        codes=stages(rng,k,d,roles)
        target=p.pipeline(codes)
        states+=len(target.rows)
        choices=[math.prod(map(len,r)) for _,r in p.layouts(target)]
        layouts+=len(choices)>1
        variants+=sum(choices)>len(choices)
        t=time.perf_counter()
        out=first(target)
        elapsed+=time.perf_counter()-t
        if out is None:
            continue
        if target!=p.pipeline(out):
            raise ArithmeticError("invalid reconstruction")
        too_long+=len(out)>d
        hits+=1
    return dict(width=k,depth=d,roles=roles,tasks=n,hits=hits,total_states=states,
                too_long=too_long,multiple_layouts=layouts,ambiguous=variants,
                solve_s=round(elapsed,4))


def main():
    rng=Random(9263)
    rows=[record(rng,k,d,l,400) for k in (3,4,5) for d in (3,6)
          for l in ("IAB",p.ROLES)]
    rows.extend(record(rng,6,d,p.ROLES,80) for d in (3,5,7))
    with (HERE/"stream-peel-9263.json").open("x") as f:
        print(json.dumps(rows,sort_keys=True),file=f)
    print({k:sum(r[k] for r in rows) for k in ("tasks","hits","too_long",
                "multiple_layouts","ambiguous","solve_s")})


if __name__=="__main__":
    main()
