"""Run small public searches without consulting the transfer ladder."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import radius as r, xor_search
from .domain import HERE, seed

KEY=9182
MODES={"exact":KEY,"spot":9185}
ARMS=("live","fixed","early","flat","restart")
BANKS=("first","second")


def fit(key,role,pool,spot):
    basis=r.bank(role)
    logs={name:np.zeros(r.PROGRAMS) for name in ARMS}
    traces={"g0":logs["live"].tolist()}
    stats=[]
    seconds={k:0. for k in (*ARMS,"zero","lag")}
    best=-np.inf
    slope=[]
    for g in range(1,r.VISITS+1):
        k=seed("radius",key,g)
        school=r.School(k,basis,pool,spot)
        z=np.random.default_rng(seed(k,"outer")).normal(size=(r.P,r.PROGRAMS))
        live=logs["live"]
        data={}
        for name in ("live","fixed","early","zero","lag"):
            if name in ("zero","lag") and g not in (3,5,6):
                continue
            start=perf_counter()
            changed=name in ("zero","lag")
            base=live if changed else logs[name]
            prior=live if name=="live" else np.zeros_like(live)
            if name=="early" and g>1:
                prior=np.array(traces["g1"])
            if name=="lag":
                prior=np.array(traces[f"g{g-2}"])
            child,data[name]=r.outer(school,base,prior,z)
            if not changed:
                logs[name]=child
            if name=="live":
                traces[f"g{g}"]=child.tolist()
            elif changed or g==r.VISITS:
                traces[f"{name}{g}"]=child.tolist()
            seconds[name]+=perf_counter()-start
        for name in ("flat","restart"):
            start=perf_counter()
            actor,credit,data[name]=r.flat(school,seed(k,"flat"),logs[name] if name=="flat" else 0.)
            if name=="flat":
                logs[name]=actor
            else:
                slope.append(credit)
                high=max(data[name]["score"])
                if high>best:
                    logs[name]=actor
                    best=high
            seconds[name]+=perf_counter()-start
        stats.append(data)
        print(role,g,round(sum(seconds.values()),2),flush=True)
    estimates=np.mean(slope,axis=0)
    traces["slope"]=np.clip(np.log(np.maximum(.05,abs(estimates)*np.sqrt(r.PROGRAMS))),-2.,2.).tolist()
    direct={k:logs[k].tolist() for k in ("flat","restart")}
    return dict(basis=basis.tolist(),rules=traces,direct=direct,visits=stats,seconds=seconds)


def run(mode):
    key=MODES[mode]
    out=HERE/f"radius-fit-{key}.json"
    if out.exists():
        raise FileExistsError(out)
    t=perf_counter()
    xor_search.functions()
    with ThreadPoolExecutor(9) as pool:
        banks={role:fit(key,role,pool,mode=="spot") for role in BANKS}
    files=("radius.py","radius_fit.py","radius-menu-9181.json","xor.cpp","xor.py","xor_search.py")
    cost=dict(training=r.VISITS*2*r.P*r.ROUNDS*2*r.P*48,jury=r.VISITS*2*r.P*192,
              padded_prompt=32*448,generated=32*13)
    data=dict(key=key,mode=mode,banks=banks,per_full_arm_per_bank=cost,seconds=perf_counter()-t,
              hashes={p:sha256((HERE/p).read_bytes()).hexdigest() for p in files})
    with out.open("x") as f:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    import sys
    run(sys.argv[1])
