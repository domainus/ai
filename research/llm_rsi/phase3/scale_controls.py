"""Fixed probe sets found after the public scale measurement."""
from itertools import combinations
import json

import numpy as np

from . import scale as z


def sweep(data,n):
    scout = data["scout"].mean(1)
    jury = data["jury"].mean(1)
    strong = data["strong"]
    rows = []
    for choices in combinations(range(len(z.GRID)),n):
        picks = np.array(choices)[scout[:,choices].argmax(1)]
        idx = np.arange(len(picks)),picks
        rows.append((strong[idx].mean(),jury[idx].mean(),choices))
    return max(rows),max(rows,key=lambda row:row[1])


if __name__=="__main__":
    data = z.decode(json.loads(z.OUT.read_bytes())["data"])
    for n in (2,3,4):
        print(n,sweep(data,n))
    a = data["strong"].reshape(len(z.ARMS),6,z.WORLDS,-1)
    avg = a.mean((0,2))
    print("age",z.GRID[avg.argmax(1)],avg.max(1).mean())
    a = a.reshape(-1,len(z.GRID))
    q = z.three(data["scout"][:,:,z.LOOK])["quadratic"]
    print("quadratic delta",(a[np.arange(len(a)),q]-a[:,3]).reshape(
          len(z.ARMS),6,z.WORLDS).mean((0,2)))
