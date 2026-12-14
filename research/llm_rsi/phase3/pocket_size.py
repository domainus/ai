"""49A. A zero-node-saving theorem suggests a fixed ranking change."""

from collections import Counter
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import pocket_engine as s
from .pocket_trial import HERE,STEPS,CASES,SLOTS,TRIES,WIDTHS,BUDGET,small,suite,rates

KEY=9314


def collect(active):
    total=Counter()
    bank=()
    work=Counter()
    start=perf_counter()
    for g in range(1,STEPS+1):
        data=suite([KEY,g],10+(g%2),10,CASES)
        r=s.run(*data,96,bank,log=96,policy=6)
        total.update(c for c,_ in r["proofs"] if small(c))
        total.update(dict(zip(bank,r["uses"].tolist())))
        if active:
            bank=tuple(c for c,_ in total.most_common(SLOTS))
        work.update(r["stats"])
    ranked=sorted(total,key=total.get,reverse=True)
    if active and tuple(ranked[:SLOTS])!=bank:
        raise ArithmeticError("tie mismatch")
    large=[c for c in ranked if len(c)>2]
    value=sorted(large,key=lambda c:(len(c)-2)*total[c],reverse=True)
    return dict(count=ranked[:SLOTS],skip=large[:SLOTS],scale=value[:SLOTS]),dict(
        wall=perf_counter()-start,work=work,unique=len(ranked))


def assess():
    options={"g0":[]}
    build={}
    for arm in ("static","live"):
        picks,build[arm]=collect(arm=="live")
        options.update({arm+"_"+name:rules for name,rules in picks.items()})
        options[arm+"_trim"]=[c for c in picks["count"] if len(c)>2]
    test={name:{} for name in options}
    for w in WIDTHS:
        data=suite([KEY,"transfer",w],w,w,CASES,TRIES)
        names=list(options)
        np.random.default_rng(w).shuffle(names)
        traces={}
        for name in names:
            start=perf_counter()
            r=s.run(*data,BUDGET,options[name],policy=2)
            hits=(r["counts"][:,0].reshape(-1,TRIES)==1).sum(1).tolist()
            traces[name]=(r["counts"][:,:2],r["solutions"][r["counts"][:,0]==1])
            test[name][w]=dict(kernel=r["seconds"],wall=perf_counter()-start,
                               stats=r["stats"],successes=hits,rates=rates(hits))
        for arm in ("static","live"):
            if not all(np.array_equal(a,b) for a,b in zip(traces[arm+"_count"],traces[arm+"_trim"])):
                raise ArithmeticError("removing two-cell rules altered a search")
    return dict(key=KEY,build=build,options=options,test=test)


if __name__=="__main__":
    s.native()
    d=assess()
    d["sources"]={name:sha256((HERE/name).read_bytes()).hexdigest() for name in
                  ("domain.py","pocket.py","pocket_engine.py","pocket.cpp",
                   "pocket_trial.py","pocket_size.py")}
    for k,v in d["test"].items():
        print(k,[sum(x["stats"][s] for x in v.values()) for s in ("hit","nodes","reads")],
              sum(x["kernel"] for x in v.values()))
    with (HERE/f"pocket-size-{KEY}.json").open("x") as f:
        json.dump(d,f,sort_keys=True,allow_nan=False)
        f.write("\n")
