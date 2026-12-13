"""One public check of the critical sampling predictions in CROSSINGS.md."""
import json
from math import sqrt
from pathlib import Path

import numpy as np

from . import crossings as a


def stats(x):
    return dict(count=int((x>0).sum()),rate=float((x>0).mean()),mean=float(x.mean()),
                sd=float(x.std(ddof=1)),median=float(np.median(x)))


def scalar(rng):
    rows = []
    shape = 128,a.SIZE
    for _ in range(a.SCALARS//shape[0]):
        h,z,e = rng.standard_normal((3,*shape))
        y = a.RHO*h+sqrt(1-a.RHO**2)*e
        v = (np.sign(y)*h).mean(-1)
        rows.append([v-a.copying(h,z,lam/a.SIZE).mean(-1) for lam in a.DELTA])
    return np.concatenate(rows,axis=1)


def batch(rng,n,mu):
    h,z = rng.standard_normal((2,n,a.t.K,a.t.M))
    mask,e,y = a.boards(rng,h)
    smooth,direct,passive,phi = a.other(h,mask,e,y)
    tied,cost = a.interventions(rng,n)
    flags = a.boards(rng,tied)[0][...,:2]
    active = smooth+mu*flags.mean(-1)
    rows = [smooth,direct,active,passive,phi*(a.low_rate(False)-a.low_rate(True))]
    counts = []
    for g in a.SIGMAS:
        grade,change = a.gamma_pair(h,z,mask,g)
        rows.append(grade)
        counts.append(change)
    return np.stack(rows),np.stack(counts),cost


def run(key):
    prediction = json.loads(Path(__file__).with_name("crossings_forecast.json").read_bytes())
    rng = np.random.default_rng(key)
    toy = [stats(x) for x in scalar(rng)]
    mu = a.maximum(a.t.M)
    means,flips,total = [],[],0
    for _ in range(a.BOARDS//4):
        raw,change,cost = batch(rng,4*a.N,mu)
        total += cost
        means.append(raw.reshape(len(raw),4,-1).mean(-1))
        flips.append(change.reshape(len(change),4,-1).sum(-1))
    panels = np.concatenate(means,axis=1)
    changes = np.concatenate(flips,axis=1)
    names = ["smooth","direct","active","passive","integrated"]
    summary = {k:stats(v) for k,v in zip(names,panels)}
    paired = [dict(stats(v),changed=int(m.sum()),no_change=int((m==0).sum()))
              for v,m in zip(panels[len(names):],changes,strict=True)]
    checks = dict(scalar=[abs(cell["rate"]-round(sum(p)/2,4))<=.035
                          for cell,p in zip(toy,prediction["scalar"],strict=True)],
                  paired=[abs(cell["rate"]-round(p["correct"],4))<=.08
                          for cell,p in zip(paired,prediction["boards"],strict=True)],
                  means=[abs(summary[k]["mean"]-v)<=.012 for k,v in
                         zip(names[:4],[-.8900,.0760,.0862,.3336],strict=True)],
                  correct=[summary[k]["rate"]>.90 for k in ("active","passive")])
    return dict(key=key,scalar=toy,summary=summary,paired=paired,checks=checks,
                attempted_tie_vectors=total,panel_rows=names+list(a.SIGMAS),
                values=panels.tolist(),changed=changes.tolist())


if __name__=="__main__":
    print(json.dumps(run(8222),separators=(",",":"),allow_nan=False))
