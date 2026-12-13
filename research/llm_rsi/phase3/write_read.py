"""Nested trial counts and the public vetoes in WRITE.md."""

import json
import numpy as np

from . import breed_gate as gate, write_fit as f, write_reset as reset


def stats(data,role):
    lookup=dict(data["lookup"])
    if role=="recipient":
        lookup["unedited"]=-1
    elif role!="direct":
        raise ValueError("role")
    rows={}
    for name,a in lookup.items():
        observations=[]
        for r in data["records"]:
            pos=r["lookup"][a] if role=="recipient" else a
            observations.append(r["scores"][role][pos])
        cells=np.array([[int(x,17) for x in row["hits"]] for row in observations])
        days=cells.reshape(len(observations),len(reset.LADDER),32)
        solved=gate.rates(days)
        p=solved.mean((1,2,3))
        ladder=solved[0].mean((0,2))
        d=max((k for k,v in zip(reset.LADDER,ladder,strict=True) if v>=.50),default=0)
        practice=float(np.mean([u["practice"] for u in observations]))
        actual=float(np.mean([u["feedback"] for u in observations]))
        rows[name]=dict(p=p.tolist(),d=d,ladder=ladder.tolist(),gap=practice-p[0],soft=actual-p[0],
                        day=solved[0].mean((1,2)).tolist())
    return rows


def screen(tab):
    live=[tab[f"g{j}"] for j in range(f.K+1)]
    gains=[live[g]["p"][0]-max(q["p"][0] for q in live[:g]) for g in range(1,f.K+1)]
    full=["g0",*f.ARMS[1:]]
    rivals=full+["fixed_C","fixed_R"]+[h+str(f.K) for h in f.INTERVENTIONS]
    if "unedited" in tab:
        rivals.append("unedited")
    margins=[live[-1]["p"][j]-max(tab[h]["p"][j] for h in rivals) for j in (0,1)]
    swaps={h:[live[g]["p"][0]-tab[h+str(g)]["p"][0] for g in range(3,f.K+1)]
           for h in f.INTERVENTIONS}
    late=[min(t) for t in zip(*swaps.values(),strict=True)]
    checks=dict(records=sum(v>=.002 for v in gains)>=3,
                margin=min(margins)>=.01,
                frontier=live[-1]["d"]>max(tab[h]["d"] for h in full),
                retention=live[-1]["p"][2]>=live[0]["p"][2],
                gap=max(abs(x["gap"]) for x in live)<=.15,
                swaps="unedited" not in tab or sum(v>=.002 for v in late)>=2)
    return dict(passed=all(checks.values()),checks=checks,swaps=swaps,margins=margins,
                records=gains,late=late)


if __name__=="__main__":
    for mode,file in reset.OUT.items():
        data=json.loads(file.read_bytes())
        for role in reset.ROLES:
            t=stats(data,role)
            print(mode,role,screen(t))
            for name,row in t.items():
                print(name,*[round(v*100,3) for v in row["p"]],row["d"],round(row["gap"]*100,3))
