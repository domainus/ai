"""Post hoc attribution on fresh public worlds. No use as another selection set."""
from hashlib import sha256
from itertools import permutations
import json
from time import perf_counter

import numpy as np

from . import twins as t, twins_learn as c, twins_transfer as v
from .domain import HERE

KEY = 8193
OUTPUT = HERE/f"twin-order-{KEY}.json"


def schedules(rows):
    first = rows[0]["self"]["program"]
    fifth = rows[4]["self"]
    later = fifth["program"]
    if first["code"]!=t.BASIC or later["code"]!="D3D8C5F4":
        raise ValueError("wrong intervention")
    codes = ["".join(s) for s in permutations(("D3","D8","C5","F4"))]
    # G1 with C4, G1 with the new schedule, G5 with C4, G5 C4 refit on the same slate.
    controls = [first,dict(first,code=later["code"]),dict(later,code=t.BASIC),fifth["rules"][0]]
    return controls+[dict(later,code=z) for z in codes]


def grade(table):
    counts = np.array([v.units(z) for z in table],dtype=np.int64)
    den = v.units(dict(valid=[[16]*v.COUNT]*len(v.WIDTHS)))
    new = counts[4]
    gains = new-counts[[2,3]]
    rank = 1+(counts[4:]>new).sum(0)
    ties = (counts[4:]==new).sum(0)
    return dict(fixed_weight_effect=((counts[[1,4]]-counts[[0,2]])/den).tolist(),
                gains=(gains/den).tolist(),rank=rank.tolist(),ties=ties.tolist(),
                effect=bool((50*gains[:,:2]>=den[:2]).all()),
                order=bool((rank[:2]+ties[:2]-1<=6).all()))


def main():
    start = perf_counter()
    raw = c.LOCK.read_bytes()
    rules = schedules(json.loads(raw)["history"]["blind"])
    mats,cal,report = v.calibrate(KEY,rules)
    table = [report(b,"standard") for b in mats]
    stats = grade(table)
    out = dict(key=KEY,lock=sha256(raw).hexdigest(),rules=rules,practice=cal,results=table,
               stats=stats,seconds=perf_counter()-start)
    with OUTPUT.open("x") as f:
        print(json.dumps(out,allow_nan=False,separators=(",",":")),file=f)
    print(stats)


if __name__=="__main__":
    main()
