"""Measure the public first-output frontier and replay every test."""

from hashlib import sha256
import json
from math import comb
import time

import numpy as np

from . import stream_posterior as s
from .domain import HERE

RUNG=(6,8,10,12,14,16)
TRIALS=(1,4,16)


def rates(hit):
    n=hit.shape[1]
    return [float(np.mean([1-comb(n-int(h),k)/comb(n,k) for h in hit.sum(1)]))
            for k in TRIALS]


def summary(data):
    return {m:dict(pooled=np.mean([v[m]["rates"] for v in data.values()],0).tolist(),
                   star=[max((int(d) for d,v in data.items() if v[m]["rates"][i]>=.5),
                             default=0) for i in range(3)],
                   seconds=sum(v[m]["seconds"] for v in data.values()))
            for m in next(iter(data.values())) if m!="ideal"}


def receipt(when,nodes,tapes,seconds,replays):
    return dict(when=when.tolist(),rates=rates(when>0),at4=rates((when>0)&(when<=4)),
                nodes=int(nodes.sum()),seconds=round(seconds,5),replays=int(replays),
                tapes=sha256(tapes.tobytes()).hexdigest())


def run():
    s.native()
    data={}
    for d in RUNG:
        room=s.panel(9272,d,96)
        shortest=[s.t.shortest(c,g) for c,g in room]
        if not all(s.t.first(c,a)==g for (c,g),(a,_) in zip(room,shortest)):
            raise ArithmeticError("invalid reference")
        row={"ideal":dict(length=[len(x) for x,n in shortest],nodes=sum(n for x,n in shortest))}
        for m in s.METHODS:
            start=time.perf_counter()
            k,w,a=s.run(room,9273,4*d,8,16,m)
            elapsed=time.perf_counter()-start
            replays=s.check(room,k,a)
            if np.any((k>0)&(np.array(row["ideal"]["length"])[:,None]>4*d)):
                raise ArithmeticError("shorter than optimum")
            row[m]=receipt(k,w,a,elapsed,replays)
        data[d]=row
        print(d,np.mean(np.array(row["ideal"]["length"])<=4*d),
              [round(row[m]["rates"][0],3) for m in s.METHODS],flush=True)
    print(summary(data))
    with (HERE/"stream-posterior-9273.json").open("x") as f:
        print(json.dumps(dict(data=data,summary=summary(data)),sort_keys=True),file=f)


if __name__=="__main__":
    run()
