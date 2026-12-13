"""Predict first-passage and learning curves without a single training trajectory."""
import json
from math import comb
from time import perf_counter

import numpy as np

from . import frame as f
from .domain import HERE, seed

KEY, BITS, CAL, WAVES, COUNT = 8171, 12, 8192, 6, 48
OUTPUT = HERE/f"frame-law-{KEY}.json"


def admission(cosines,d=f.D):
    """P(c >= threshold) averaged over thresholds, at every plane count."""
    points = (cosines**2-f.RHO**2)/(1-f.RHO**2)
    z = points.clip(0.,1.)
    r = d//2
    mass = np.array([(comb(r-1,i)*z**i*(1-z)**(r-1-i)).mean() for i in range(r)])
    # At rank zero c is exactly rho. For 1..r-1 the beta law is continuous.
    return np.r_[(cosines<=f.RHO).mean(),np.cumsum(mass)[:-1],1.]


def transition(p,b):
    last = len(p)-1
    table = np.zeros((last+1,last+1))
    for i,prob in enumerate(p):
        for j in range(b+1):
            table[i,min(last,i+j)] += comb(b,j)*prob**j*(1-prob)**(b-j)
    return table


def evolve(p,b=COUNT,waves=WAVES,refresh=True):
    last = len(p)-1
    step = transition(p if refresh else np.full_like(p,p[0]),b)
    prob = np.eye(last+1)[0]
    result = []
    for _ in range(waves+1):
        result.append(dict(planes=float(prob@np.arange(last+1)),complete=float(prob[-1]),
                           success=float(prob@p),law=prob.tolist()))
        prob = prob@step
    return result


def forecast(high,bits=BITS):
    rows = {}
    for name,thresholds in (("lower",high),("upper",(high-1).clip(min=0))):
        p = admission(thresholds/(1<<bits))
        rows[name] = dict(p=p.tolist(),live=evolve(p),static=evolve(p,refresh=False))
    return rows


def main():
    now = perf_counter()
    rng = np.random.default_rng(seed("frame",KEY))
    h = np.concatenate([f.cutoffs(f.projected(rng,128),BITS) for _ in range(CAL//128)])
    data = dict(key=KEY,n=len(h),bits=BITS,waves=WAVES,count=COUNT,
                bins=np.bincount(h,minlength=(1<<BITS)+1).tolist(),**forecast(h),
                seconds=perf_counter()-now)
    with OUTPUT.open("x") as dest:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=dest)
    for mode in ("live","static"):
        for row in data["lower"][mode]:
            print(mode,*[round(row[k],5) for k in ("planes","success","complete")])


if __name__=="__main__":
    main()
