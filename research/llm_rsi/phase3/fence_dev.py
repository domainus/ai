"""Public development check for the exact compiler. Single draw, no seal."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import fence as f, fence_check as check, radius_reset, xor as x

KEY=9188
B=512
RUNS={"all":("all",0),"all_cache":("all",4096),"cut":("cut",0),
      "lift":("lift",0),"cut_cache":("cut",4096),"lift_cache":("lift",4096)}
OUT=x.HERE/f"fence-dev-{KEY}.json"


def try_one(a,keys,w,t,mode,cache):
    t0=perf_counter()
    r=f.prove(a,t,t*16,mode,keys=keys,w=w,cache=cache)
    wall=perf_counter()-t0
    if (r.status<0).any() or r.visits.max()>16*t:
        raise ArithmeticError("rejected a planted map or overspent")
    for j in np.flatnonzero(r.status==1):
        if not x.check(a[j],t,x.program(a.shape[1],r.paths[j])):
            raise ArithmeticError("false positive")
    solved=[int(((r.status==1)&(r.visits<=t*q)).sum()) for q in (1,4,16)]
    return dict(solved=solved,seconds=round(wall,5),jumped=int((r.jumps>0).sum()),
                **{name:int(getattr(r,name).sum()) for name in
                   ("visits","actions","forced","failures","jumps","hits")})


def panel(n,t,w):
    a=x.tight(KEY,n,t,B)
    keys=np.random.default_rng(x.seed(KEY,"walk",n,t)).bit_generator.random_raw(B)
    with ThreadPoolExecutor(len(RUNS)) as pool:
        results=dict(zip(RUNS,pool.map(lambda job:try_one(a,keys,w,t,*job),RUNS.values())))
    print((n,t),{k:r["solved"] for k,r in results.items()},flush=True)
    return results


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    exact={n:check.exact(n) for n in range(2,5)}
    family=[check.family(j) for j in range(8)]
    demo=radius_reset.demonstration(KEY)
    results={f"{n}/{t}":panel(n,t,demo) for n,t in
             ((12,48),(12,72),(16,64),(16,100),(20,120))}
    code={p:sha256((x.HERE/p).read_bytes()).hexdigest() for p in
          ("domain.py","xor.cpp","xor.py","xor_law.py","radius_reset.py","fence.cpp",
           "fence.py","fence_check.py","fence_dev.py")}
    data=dict(key=KEY,tasks=B,code=code,exact=exact,family=family,dev=results,demo=demo.tolist())
    print(json.dumps(data,indent=2,allow_nan=False),file=OUT.open("x"))


if __name__=="__main__":
    main()
