"""Dispute fit on retired cases and predeclared public forecast checks."""

import json
from hashlib import sha256

import numpy as np

from . import dispute as d


def forecast():
    d.fit.net.deterministic()
    mdl=d.fit.load("blind",json.loads(d.fit.OUT.read_bytes()))
    bank,w0,w6,z6,_=d.prepare(9072,256,mdl,d.fit.net.r.load("live"))
    i,j=np.nonzero(w0!=w6)
    y=w6[i,j]==((bank.policy[i]&d.sql.bits(64)[j])!=0)
    for mode in d.fit.MODES:
        scores=d.observations(bank,w0,w6,z6,mode)
        m=d.diagnose(scores,y)
        yield mode,m


def predict(m):
    for name,(x,k,floors) in d.ARMS.items():
        trace=[]
        for f in floors:
            x=m.logit(d.action(x,k,f))
            trace.append(d.logistic(x))
        yield name,trace


def check(data):
    if (data["key"]!=d.KEY or len(data["records"])!=d.VISITS or
            sum(r["disputes"] for r in data["records"])!=data["counts"][0] or
            any(sha256((d.HERE/k).read_bytes()).hexdigest()!=v for k,v in data["hashes"].items())):
        raise ValueError("wrong study")
    strong,blind=(data["results"][mode] for mode in d.fit.MODES)
    def trajectories(result):
        tab=result["paths"]
        if set(tab)!=set(d.ARMS) or any(len(trace)!=d.VISITS for trace in tab.values()):
            raise ValueError("incomplete trajectories")
        return {name:[d.logistic(t["x"]) for t in trace] for name,trace in tab.items()}
    strong_paths=trajectories(strong)
    paths=trajectories(blind)
    diag=blind["diagnosis"]
    def within(name,lo,hi):
        x=diag[name]
        return x is not None and lo<=x<=hi
    def robust(names,above):
        return all((min(paths[n][-2:])>.5 if above else max(paths[n][-2:])<.5) for n in names)
    checks=dict(accurate=2*data["counts"][1]>data["counts"][0],
                strong=all(row==strong_paths["cold"] for row in strong_paths.values())
                       and min(strong_paths["cold"][-2:])>.5,
                selection=diag["old"]<.5<diag["balanced"]<=diag["new"],
                fold=within("critical",7,30),floor=within("floor",.15,.45),
                pulse=within("pulse",.12,.39),
                below=robust(("cold","split","small"),False),
                above=robust(("warm","mild","pulse","balanced","floor"),True))
    return dict(checks=checks,passed=all(checks.values()),strong=strong_paths["cold"],blind=paths)


if __name__=="__main__":
    if d.OUT.exists():
        print(json.dumps(check(json.loads(d.OUT.read_bytes())),indent=2))
    else:
        for mode,mass in forecast():
            print(mode,d.thresholds(mass))
            for name,values in predict(mass):
                print(name," ".join(f"{x:.4f}" for x in values))
