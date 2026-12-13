"""Apply the fixed 35B screen. All proportions average equally over clients."""

from hashlib import sha256
import json

import numpy as np

from . import peel_reset as r, breed_gate as gate
from .domain import HERE

G=tuple(f"g{i}" for i in range(7))
FULL=("g0","hand","committee",*r.f.PATHS[1:])
ALL=set(FULL)|set(G)|{f"{k}{i}" for i in range(3,7) for k in r.f.SWAPS}


def stats(days,role):
    if (len(days)!=r.DAYS or role not in r.ROLES or
            any(d["index"]!=i or set(d["scores"])!=ALL for i,d in enumerate(days))):
        raise ValueError("incomplete resets")
    tab={}
    for name in days[0]["scores"]:
        blocks=[d["scores"][name][role] for d in days]
        raw=np.stack([r.unpack(row["hits"]) for row in blocks])
        p=gate.rates(raw)
        means=p.mean((1,2,3,4))
        sizes=p[0].mean((0,1,3))
        d=max((s for s,v in zip(r.LADDER,sizes,strict=True) if v>=.50),default=0)
        practice=sum(x["practice"] for x in blocks)/(raw.size*r.TRIES)
        tab[name]=dict(p=means.tolist(),d=d,rung=sizes.tolist(),gap=float(practice-means[0]),
                       reward=float(np.mean([x["feedback"] for x in blocks])-means[0]),
                       day=p[0].mean((1,2,3)).tolist())
    return tab


def screen(table,role):
    line=[table[x] for x in G]
    gains=[a["p"][0]-max(q["p"][0] for q in line[:i]) for i,a in enumerate(line) if i]
    margins=[line[-1]["p"][k]-max(table[x]["p"][k] for x in FULL) for k in (0,1)]
    swaps={x:[line[g]["p"][0]-table[x+str(g)]["p"][0] for g in range(3,7)] for x in r.f.SWAPS}
    late=[min(row) for row in zip(*swaps.values(),strict=True)]
    fields=dict(records=sum(x>=.002 for x in gains)>=3,margin=min(margins)>=.01,
                frontier=line[-1]["d"]>max(table[x]["d"] for x in FULL),
                retain=line[-1]["p"][2]>=line[0]["p"][2],
                gap=max(abs(row["gap"]) for row in line)<=.15,
                causal=role=="direct" or sum(x>=.002 for x in late)>=2)
    return dict(passed=all(fields.values()),gains=gains,margins=margins,checks=fields,
                swaps=swaps,late=late)


def results(path):
    data=json.loads(path.read_bytes())
    if any(sha256((HERE/k).read_bytes()).hexdigest()!=v for k,v in data["hashes"].items()):
        raise ValueError("source drift")
    for role in r.ROLES:
        table=stats(data["records"],role)
        yield role,table,screen(table,role)


if __name__=="__main__":
    for mode,path in r.OUT.items():
        for role,tab,decision in results(path):
            print(mode,role,decision)
            for k in (*G,*FULL[1:]):
                print(k,*[round(z*100,3) for z in tab[k]["p"]],tab[k]["d"],round(tab[k]["gap"]*100,3))
