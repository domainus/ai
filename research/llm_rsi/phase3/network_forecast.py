"""Separate public forecasts and outcomes. Sampling and cap pairing in CALIBRATION.md."""
from hashlib import sha256
import json
from math import log, sqrt
import sys
from time import perf_counter

import numpy as np

from . import network as net, network_law as law
from .domain import HERE, seed

COUNT = 4096
DENSITY = (.475,.515,.605,.615,.635,.655)
CAPS = (64,256)
LOCK = HERE/"network-forecast-8121.json"
SOURCES = ("network.cpp","network.py","network_law.py","network_forecast.py","CALIBRATION.md",
           "domain.py")


def cases(key, density, predicting):
    k,m = net.SITES,net.OPTIONS
    rng = np.random.default_rng(seed("calibration",key,density))
    sparse = density<.6
    mu,bias = law.moments(k,m,law.effective(density),2)
    w = 1. if sparse else float(1/mu)
    radius = (1+w)*sqrt(log(48/.01)/(2*COUNT))
    measure = np.zeros(COUNT,float)
    spent = np.empty(COUNT,int)
    solved = np.empty(COUNT,bool)
    for i in range(0,COUNT,128):
        n = min(128,COUNT-i)
        sl = slice(i,i+n)
        if predicting and not sparse:
            a = law.null(rng,n,k,m,density)
        else:
            truth = rng.integers(m,size=(n,k))
            a = net.draw(rng,truth,m,np.full(n,density,dtype=np.float64))
        order = np.broadcast_to(np.arange(m),(n,1,k,m))
        picks,cost = net.solve(a,order,np.zeros((n,1,k),np.int32),max(CAPS))
        valid = picks[:,0,0]>=0
        if predicting and sparse:
            for j in np.flatnonzero(valid):
                measure[i+j] = 1/sum(law.alternatives(a[j],picks[j,0]))
        elif predicting:
            measure[sl] = valid*w
        else:
            measure[sl] = (picks[:,0]==truth).all(-1)
        spent[sl] = cost.ravel()
        solved[sl] = valid
    rows = []
    for cap in CAPS:
        keep = (spent<=cap)&solved
        row = dict(density=density,cap=cap,valid=int(keep.sum()),n=COUNT)
        if predicting:
            estimate = float(measure[keep].sum()/COUNT)
            local = float(bias) if sparse else 0.
            row.update(method="local" if sparse else "null",estimate=estimate,mu=float(mu),
                       bias=local,band=[max(0.,estimate-radius-local),min(1.,estimate+radius)])
        else:
            row.update(correct=int(measure[keep].sum()))
        rows.append(row)
    return rows


def main(predicting):
    start = perf_counter()
    sources = {name:sha256((HERE/name).read_bytes()).hexdigest() for name in SOURCES}
    if not predicting:
        plan = json.loads(LOCK.read_bytes())
        if plan["sources"]!=sources or plan["key"]!=8121:
            raise ValueError("forecast provenance")
    key = 8121 if predicting else 8122
    rows = []
    for density in DENSITY:
        rows.extend(cases(key,density,predicting))
        print(rows[-2:],flush=True)
    record = dict(key=key,sources=sources,rows=rows,seconds=perf_counter()-start)
    dest = LOCK
    if not predicting:
        for forecast,obs in zip(plan["rows"],rows,strict=True):
            if any(forecast[f]!=obs[f] for f in ("cap","density","n")):
                raise ValueError("forecast layout")
            lo,hi = forecast["band"]
            obs["inside"] = lo<=obs["correct"]/COUNT<=hi
        index = {(x["density"],x["cap"]):x for x in rows}
        checks = []
        for cap in CAPS:
            low,high = index[.615,cap],index[.655,cap]
            checks.append(high["valid"]>low["valid"] and high["correct"]<low["correct"])
        record.update(forecast=sha256(LOCK.read_bytes()).hexdigest(),ordering=checks,
                      passed=all(checks) and all(x["inside"] for x in rows))
        print(record["passed"],record["ordering"])
        dest = HERE/"network-response-8122.json"
    with dest.open("x") as out:
        json.dump(record,out,separators=(",",":"),allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    if sys.argv[1:] not in (["predict"],["observe"]):
        raise SystemExit("use predict or observe")
    main(sys.argv[1]=="predict")
