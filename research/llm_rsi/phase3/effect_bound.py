"""Run-specific ceiling for choosing among realized optimizer edits, even in hindsight."""

import json
from math import comb
from fractions import Fraction as Q
import numpy as np

from . import effect_reset as r


def envelope(hits,k):
    """Max before averaging recipients. Use exact integer successes among all subsets."""
    if hits.dtype.kind not in "iu" or hits.min()<0 or hits.max()>16:
        raise ValueError("hit count")
    programs,sizes,cases,reports=hits.shape
    total=comb(16,k)
    tab=np.array([total-comb(16-s,k) for s in range(17)],dtype=np.int64)
    per=tab[hits].sum(axis=(1,3))
    denom=sizes*cases*reports*total
    return [Q(int(x),denom) for x in per.sum(1)],Q(int(per.max(0).sum()),denom)


def run(record):
    rows=record["records"]["recipient"]
    values=np.array([[int(c,17) for c in e["hits"]]for e in rows],np.int16)
    hits=values.reshape(len(rows),len(r.LADDER),r.COUNT,32)
    index={d[o]["fixed_ridge"] for d in record["lookup"].values() for o in r.fit.JOBS}
    if len(index)!=1:
        raise ValueError("ambiguous fixed rule")
    ref=index.pop()
    result={}
    for k in (1,4,16):
        programs,any_choice=envelope(hits,k)
        fixed=programs[ref]
        result[str(k)]={n:str(v) for n,v in dict(ridge=fixed,one=max(programs),
                          adaptive=any_choice,deficit=fixed+Q(1,100)-any_choice).items()}
    return result


if __name__=="__main__":
    for mode,path in r.PATHS.items():
        print(mode,run(json.loads(path.read_bytes())))
