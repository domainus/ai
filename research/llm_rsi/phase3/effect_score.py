"""Exact retry estimator, public planning and recipient screens."""

import json
import numpy as np

from . import breed_gate as bg, effect_reset as r


def report(entries):
    counts=np.stack([np.fromiter((int(c,17) for c in e["hits"]),int)
                     for e in entries]).reshape(len(entries),len(r.LADDER),r.COUNT,32)
    rates=bg.rates(counts)
    p=rates.mean((1,2,3,4))
    level=rates[0].mean((0,2,3))
    d=max((s for s,q in zip(r.LADDER,level,strict=True) if q>=.5),default=0)
    def avg(k):
        return float(np.mean([item[k] for item in entries]))
    return dict(p=p.tolist(),levels=level.tolist(),d=int(d),
                gap=float(avg("forecast")-p[0]),optimism=float(avg("practice")-p[0]),
                certified=avg("certified"))


def gate(stats,recipient):
    live=stats["edit"]
    direct=stats["direct"]
    def g(i):
        return live["g"+str(i)]
    rivals=[live[n] for n in r.fit.ARMS[1:]]
    rivals.extend(live["fixed_"+n] for n in r.fx.HAND)
    if recipient:
        rivals.append(live["unedited"])
    rivals += [g(0),direct["g6"],*[live[x+"6"] for x in r.fit.SWAPS]]
    rivals += [direct[x] for x in r.fit.ARMS[1:]]
    gains=[g(i)["p"][0]-max(g(j)["p"][0] for j in range(i)) for i in range(1,7)]
    swaps=[g(i)["p"][0]-max(live[x+str(i)]["p"][0] for x in r.fit.SWAPS) for i in range(3,7)]
    margins=[g(6)["p"][j]-max(item["p"][j] for item in rivals) for j in range(2)]
    top=max([g(0)["d"]]+[s[n]["d"] for s in stats.values() for n in r.fit.ARMS[1:]])
    checks=dict(margin=min(margins)>=.01,records=sum(x>=.002 for x in gains)>=3,
                retention=g(6)["p"][2]>=g(0)["p"][2],frontier=g(6)["d"]>top,
                gap=max(abs(g(i)["gap"]) for i in range(7))<=.05,
                causal=not recipient or sum(x>=.002 for x in swaps)>=2)
    return dict(passed=all(checks.values()),checks=checks,gains=gains,margins=margins,swaps=swaps)


def score(result,job):
    records=result["records"][job]
    refs=result["lookup"]
    if set(refs)!=set(map(str,r.fit.KEYS)):
        raise ValueError("incomplete fits")
    stats={}
    for o in r.fit.JOBS:
        table=[d[o] for d in refs.values()]
        rows={n:report([records[q[n]] for q in table]) for n in table[0]}
        if job=="recipient":
            rows["unedited"]=report([records[-1]])
        stats[o]=rows
    return dict(stats=stats,gate=gate(stats,job=="recipient"))


def main():
    for mode,path in r.PATHS.items():
        data=json.loads(path.read_bytes())
        for job in r.JOBS:
            result=score(data,job)
            print(mode,job,result["gate"])
            for name,row in result["stats"].items():
                print(name,*(f"{k}={v['p'][0]:.5f}" for k,v in row.items()
                             if k.startswith("g") or k in ("zero","ridge","fixed_ridge","unedited")))


if __name__=="__main__":
    main()
