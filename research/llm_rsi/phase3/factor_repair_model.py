"""Frozen Qwen inputs for the public intervention trial. No task outcomes."""

from itertools import product
import json

import numpy as np

from . import factor_model as model

CACHE = model.CACHE.with_name("repair")
PROMPT = """I am compiling three-term sums with as few additions as possible.
The compiler reuses an intermediate sum across rows.
At step {} of 4 stages, an addition served {} uncovered rows.
In the finished program {} rows rely on it alone. Counts cap at 8.
Its score advantage over the runner up was {} (0 lost, 1 tied, 4 high).
Should I try banning this addition and recompiling from that point?
I want to save an addition. Answer Yes or No."""
CONTEXT = [(s,d,p,h) for s,d,p,h in product(range(1,5),range(1,9),range(9),range(5))
           if p<=d]
INDEX = np.full((5,9,9,5),-1,np.int32)
INDEX[tuple(np.array(CONTEXT).T)] = np.arange(len(CONTEXT))


def encode(x):
    code=INDEX[1+(4*x[:,10]).astype(int),np.minimum(8,x[:,2]).astype(int),
               np.minimum(8,x[:,11]).astype(int),np.searchsorted([-.1,.1,.35,.75],x[:,4])]
    if (code<0).any():
        raise ValueError("inconsistent evidence")
    return code


if __name__=="__main__":
    values,meta=model.extract(CONTEXT,template=PROMPT)
    CACHE.mkdir()
    with (CACHE/"last.npz").open("xb") as out:
        np.savez(out,**values)
    with (CACHE/"receipt.json").open("x") as out:
        print(json.dumps(meta,sort_keys=True),file=out)
    print(meta)
