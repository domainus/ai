"""Post hoc audit of support changes, neutral orders and paired reset differences."""

from fractions import Fraction
import json

import numpy as np

from . import peel_forecast as p,peel_read as reader,peel_reset as r
from .domain import HERE

OUT=HERE/f"peel-recap-{r.KEY}.json"


def neutral():
    rows=json.loads(p.OUT.read_bytes())["rows"]
    counts={}
    info={}
    for name in ("g0_low","g6_low"):
        n=np.array([int(x,16).bit_count() for x in rows[name]["flags"]])
        counts[name]=n
        expected=best=Fraction()
        for a in n:
            e=int(a)
            law,_=p.counts(e)
            # Each tagged correct field falls in a uniform gap among the e errors.
            fixes=sum((e-j)*v for j,v in enumerate(law.residual))
            expected+=fixes+Fraction((p.N-e)*sum(law.correct_at),e+1)
            best+=law.covered([True]*e+[False]*(p.N-e))
        scale=p.BASE*p.N*len(n)
        info[name]=dict(random=float(expected/scale),best=float(best/scale),
                        observed_order_prediction=rows[name]["once"]["labels"])
    info["smaller_error_count"]=int((counts["g0_low"]>counts["g6_low"]).sum())
    return info


def support(mode):
    def weights(g,name):
        with np.load(r.f.CACHE/f"labels-{mode}-{name}-{g}.npz") as a:
            w=a["count"]**.5
            return w/w.sum()
    rows=[]
    for g in range(3,7):
        a=weights(g,"live")
        other={}
        for name in ("static","first","rewind","reader","probes"):
            b=weights(g,name)
            other[name]=dict(gain=int(((a>0)&(b==0)).sum()),lost=int(((b>0)&(a==0)).sum()),
                             variation=float(abs(a-b).sum()/2),added_mass=float(a[b==0].sum()))
        rows.append(other)
    return rows


def detail(path):
    out={}
    for role,table,screen in reader.results(path):
        delta={}
        for name in reader.FULL+("g1",):
            d=np.subtract(table["g6"]["day"],table[name]["day"])
            delta[name]=dict(mean=float(d.mean()),sd=float(d.std(ddof=1)),wins=int((d>0).sum()))
        out[role]=dict(screen=screen,comparisons=delta,scores={k:table[k] for k in
                                                               (*reader.G,*reader.FULL[1:])})
    return out


if __name__=="__main__":
    raw=json.loads(r.f.OUT.read_bytes())
    totals=r.peel_audit.audit(raw)
    summary=dict(uniform=neutral())
    for mode in r.f.MODES:
        summary[mode]=dict(support=support(mode),labels=sum(sum(a) for a in totals[mode].values()),
                           result=detail(r.OUT[mode]))
    with OUT.open("x") as stream:
        print(json.dumps(summary,indent=2,allow_nan=False),file=stream)
