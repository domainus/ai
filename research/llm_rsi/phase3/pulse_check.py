"""Quantitative checks for a pulse below immediate majority."""

from hashlib import sha256
import json
from math import isclose

from . import pulse as p


def prior():
    table=json.loads(p.d.OUT.read_bytes())
    return p.d.Mass(**table["results"]["blind"]["diagnosis"]["mass"])


def check(r,forecast):
    tab=r["paths"]
    if set(tab)!=set(p.ARMS) or len(r["logs"])!=p.HORIZON:
        raise ValueError("missing data")
    data={}
    for name,(k,w,fs,correct) in p.ARMS.items():
        row=[]
        for i,(obs,f) in enumerate(zip(tab[name],fs,strict=True)):
            x=p.odds(row[-1]) if i else p.X0
            a,b=obs["mass"]
            if (obs["override"]!=2*f*p.N//64 or
                    not obs["override"]//2<=obs["selected"]<=p.N-obs["override"]//2 or
                    not 0<obs["visible"]<=p.N or
                    not isclose(obs["q"],p.d.action(x,k,f/64),abs_tol=1e-13) or
                    not isclose(obs["p"],p.combine(x,a/(a+b),w),abs_tol=1e-13)):
                raise ValueError("trace")
            row.append(obs["p"])
        data[name]=row
    def same(names,i):
        return len({tab[n][i]["digest"] for n in names})==1
    if not (same(("pulse","prior"),0) and same(("weak","adjust"),0) and
            same(("balanced","heavy"),0) and all(same(("late","cold"),j) for j in range(4))):
        raise ValueError("action mismatch")
    delays=("pulse","late")
    high=("gentle","balanced","adjust",*delays)
    low=("prior","cold","split","weak","heavy")
    error={n:abs(row[-1]-forecast[n][-1]) for n,row in data.items()}
    cases=dict(delayed=(data["pulse"][0]<.5 and data["late"][4]<.5 and
                        max(data["late"][:4])<.5 and data["pulse"][5]>.55),
               terminal=all(data[n][-1]>.5 for n in high) and all(data[n][-1]<.5 for n in low),
               timing=data["pulse"][3]-data["late"][3]>.04,
               probability=max(error.values())<.055,
               shape=bool(r.get("pulse") is not None and r.get("retained") is not None and
                          7.5<r["first_fold"]<11.5 and .20<r["pulse"]<.3125<r["floor"]<.44 and
                          r["retained"]>.3125 and r["heavy"] is None))
    return dict(checks=cases,passed=all(cases.values()),data=data,errors=error)


def saved():
    r=json.loads(p.OUT.read_bytes())
    if ([a["key"] for a in r["studies"]]!=list(p.KEYS) or
            any(sha256((p.d.HERE/f).read_bytes()).hexdigest()!=v for f,v in r["hashes"].items())):
        raise ValueError("provenance")
    return [check(a,p.predict(prior())) for a in r["studies"]]


if __name__=="__main__":
    plan=p.predict(prior())
    for name,row in plan.items():
        print(name," ".join(f"{v:.4f}" for v in row))
    if p.OUT.exists():
        for s in saved():
            print("checks",s["checks"],"max error",max(s["errors"].values()))
            for name,row in s["data"].items():
                print(name," ".join(f"{v:.4f}" for v in row))
