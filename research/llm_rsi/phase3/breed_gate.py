"""Read only frozen public outcomes. Six ladder levels, eight installations per level."""

import json
from math import comb

import numpy as np

from . import breed_reset as r


def counts(record):
    numbers = np.array([int(x,17) for x in record["hits"]])
    return numbers.reshape(len(r.SIZES),8,32)


def rates(raw):
    p = np.array([[1-comb(r.TRIES-c,k)/comb(r.TRIES,k) for c in range(17)]
                  for k in (1,4,16)])
    return p[:,raw]


def aggregate(tables,name):
    daily = [t[name] for t in tables]
    data = rates(np.stack(list(map(counts,daily))))
    pooled = data.mean((1,2,3,4))
    by_rung = data[0].mean((0,2,3))
    d = max((s for s,p in zip(r.SIZES,by_rung,strict=True) if p>=.50),default=0)
    return dict(p=pooled.tolist(),d=int(d),rung=by_rung.tolist(),
                gap=float(np.mean([x["forecast"] for x in daily])-pooled[0]),
                optimism=float(np.mean([x["practice"] for x in daily])-pooled[0]),
                certain=float(np.mean([x["certified"] for x in daily])))


def screen(scores,recipient):
    live = [scores[x] for x in r.G]
    gains = [live[g]["p"][0]-max(x["p"][0] for x in live[:g]) for g in range(1,7)]
    rivals = ["g0",*r.PATHS,*r.DIRECT,*[s+"6" for s in r.fit.SWAPS]]
    if recipient:
        rivals.append("unedited")
    margins = [live[-1]["p"][i]-max(scores[x]["p"][i] for x in rivals) for i in (0,1)]
    edits = [live[g]["p"][0]-max(scores[x+str(g)]["p"][0] for x in r.fit.SWAPS)
             for g in range(3,7)]
    fields = dict(records=sum(x>=.002 for x in gains)>=3,margin=min(margins)>=.01,
                  frontier=live[-1]["d"]>max(scores[x]["d"] for x in ("g0",*r.PATHS)),
                  retention=live[-1]["p"][2]>=live[0]["p"][2],
                  swap=not recipient or sum(x>=.002 for x in edits)>=2,
                  gap=max(abs(x["gap"]) for x in live)<=.05)
    return dict(passed=all(fields.values()),checks=fields,gains=gains,margins=margins,edits=edits)


def report(data):
    result = {}
    for mode,panels in data["results"].items():
        if set(panels)!=set(map(str,r.fit.KEYS)):
            raise ValueError("missing trajectories")
        result[mode] = {}
        for tag in r.TRACKS:
            tables = [s["scores"][tag] for s in panels.values()]
            scores = {name:aggregate(tables,name) for name in tables[0]}
            result[mode][tag] = dict(scores=scores,gate=screen(scores,tag=="recipient"))
    return result


if __name__=="__main__":
    raw = json.loads(r.OUT.read_bytes())
    for mode,paths in report(raw).items():
        for name,row in paths.items():
            print(mode,name,row["gate"])
            for rival,x in row["scores"].items():
                if rival in (*r.G,*r.PATHS,*r.DIRECT,"unedited"):
                    print(rival,*[round(p,5) for p in x["p"]],x["d"],round(x["gap"],4))
