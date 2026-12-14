"""Can reassigning an offline allowance preclude even an ideal common solver?"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import log,sqrt
from time import perf_counter

import numpy as np

from . import unique as u, unique_capacity as c, unique_screen as s

KEY=9099
PER=4096
STEPS=tuple(range(22,27))
OLD="unique-strong-reset-9098.json"
OUT=u.HERE/f"unique-budget-{KEY}.json"


def pooled(values):
    means=np.mean(values,axis=0)
    return np.r_[means,means.mean()]


def measure(horizon):
    rows=s.screen(KEY,11,horizon,PER,{"base":(u.rule(B=1),(),.1)})["base"]
    return dict(rows=rows,means=pooled([x["value"] for x in rows]).tolist())


def crossing(means,cap):
    return [next((t for t,m in zip(STEPS,means) if m[j]>a),None) for j,a in enumerate(cap)]


def forecast():
    old=json.loads((u.HERE/OLD).read_bytes())["results"]["direct"]["g0"]
    x=np.array([r["value"] for r in old["rows"]])
    return np.array([pooled(1-(1-x)**(2**(t-22))) for t in STEPS])


def main():
    start=perf_counter()
    proof=c.certificate()
    cap=np.array([a["ceil"]/10**8 for a in proof])
    plan=forecast()
    radius=sqrt(log(2*4*len(STEPS)/.01)/(2*PER*4))
    print("forecast",plan,crossing(plan,cap),radius,flush=True)
    u.native()
    with ThreadPoolExecutor(4) as pool:
        monitor=list(pool.map(measure,STEPS))
    observed=np.array([m["means"] for m in monitor])
    worst=float(np.max(abs(observed-plan)))
    result=dict(predicted=crossing(plan,cap),observed=crossing(observed,cap),
                lower=crossing(observed-radius,cap),radius=radius,worst=worst,
                matched=crossing(plan,cap)==crossing(observed,cap),
                scores_ok=worst<.025)
    print("actual",observed,result)
    files=("UNIQUE_CAPACITY.md","unique_budget.py","unique_capacity.py","unique.py","unique.cpp",
           "unique_screen.py",OLD)
    return dict(key=KEY,steps=STEPS,n=PER,proof=proof,forecast=plan.tolist(),monitor=monitor,result=result,
                seconds=perf_counter()-start,hashes={f:sha256((u.HERE/f).read_bytes()).hexdigest() for f in files})


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    record=main()
    with OUT.open("x") as handle:
        print(json.dumps(record,allow_nan=False,separators=(",",":")),file=handle)
