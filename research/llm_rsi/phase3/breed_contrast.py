"""Static challenger using only scalar scores from random tests of the same cost."""

from fractions import Fraction
from itertools import combinations
import json
from math import comb
from time import perf_counter

import numpy as np

from . import breed_sql as sql, breed_reset as reset
from .domain import HERE, seed

OUT = HERE/"breed-contrast-9024.json"
RULES = ("moment","ridge","random")


def slope(n,b,k):
    """Expected signed score contrast for one report containing i and excluding j."""
    total = sum(Fraction(comb(k-1,t)*comb(n-k-1,b-1-t),2**(k-t))
                for t in range(min(k,b)))
    return total/comb(n,b)


def verify():
    checked = 0
    for n in range(2,10):
        for b in range(1,n):
            slates = list(combinations(range(n),b))
            for k in range(1,n):
                fixed = set(range(k))
                exact = sum(Fraction(int(0 in x)-int(n-1 in x),2**len(fixed.difference(x)))
                            for x in slates)/len(slates)
                if not exact==slope(n,b,k)>0:
                    raise ArithmeticError((n,b,k))
                checked += 1
    return checked


def predict(x,feedback):
    """Fixed regularization of one quarter of mean uncentered Bernoulli variance × m."""
    m = x.shape[1]
    fraction = float(x[0,0].mean())
    a = x-x.mean(1,keepdims=True)
    y = feedback-feedback.mean(1,keepdims=True)
    c = a.swapaxes(1,2)@y[...,None]
    gram = a.swapaxes(1,2)@a
    ridge = np.linalg.solve(gram+np.eye(a.shape[2])*(m*fraction*(1-fraction)/4),c)
    return np.stack([c[...,0],ridge[...,0]])


def solve(s,mode,key):
    rng = np.random.default_rng(key)
    z = rng.normal(size=(len(s.start),70,s.n))
    tests = sql.choose(z,s.cost)
    # First 69 common random observations. For each rule the last measurement
    # checks its own single proposal. Random instead queries another random slate.
    offered = tests[:,:69]
    observed = sql.rate(offered[None],s.practice,s.fit_errors if mode=="blind" else None)[0]
    x = (offered[...,None]&sql.bits(s.n))!=0
    y = predict(x,observed)
    answer = np.concatenate([sql.choose(y,s.cost),tests[None,:,-1]])
    final = sql.rate(answer[...,None],s.practice,s.fit_errors if mode=="blind" else None)[...,0]
    index = observed.argmax(1)
    best = offered[np.arange(len(index)),index]
    # Unconditional transfer of fitted answer. Keep random best of 70 for comparison.
    answer[-1] = np.where(final[-1]>observed.max(1),answer[-1],best)
    final[-1] = np.maximum(final[-1],observed.max(1))
    return answer,final


def measure(mode):
    acc = {n:dict(hits="",practice=[],forecast=[],certified=[]) for n in RULES}
    for k in reset.SIZES:
        for i in range(4):
            s,h,d = reset.restart(i,k)
            choices,earned = solve(s,mode,seed("static-fit",reset.KEY,i,k))
            if not (np.bitwise_count(choices)==s.cost).all():
                raise ArithmeticError("budget")
            remaining = s.client[None]&~choices[...,None]
            ok = ((h^d)[None,:,None]&remaining)==0
            predicted = np.ldexp(1.,-np.bitwise_count(remaining).astype(np.int16))
            for j,name in enumerate(RULES):
                row = acc[name]
                hits = ok[j].reshape(2,16,-1).sum(1)
                row["hits"] += "".join("0123456789abcdefg"[x] for x in hits.flat)
                row["practice"].append(float(earned[j].mean()))
                row["forecast"].append(float(predicted[j].mean()))
                row["certified"].append(float((remaining[j]==0).mean()))
    return {n:{k:(v if k=="hits" else float(np.mean(v))) for k,v in row.items()}
            for n,row in acc.items()}


def main():
    t = perf_counter()
    result = dict(checks=verify(),modes={mode:measure(mode) for mode in reset.fit.MODES})
    result["seconds"] = perf_counter()-t
    with OUT.open("x") as f:
        print(json.dumps(result,allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    main()
