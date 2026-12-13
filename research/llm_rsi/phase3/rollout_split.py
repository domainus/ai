"""Post hoc accounting of rejected joint changes on spent developer panels."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import rollout_learn as learn, rollout_rule as r
from .domain import HERE


def difference(school, old, proposed, target, truth):
    def quality(p):
        w = school.apply(p)
        return np.array([learn.alignment(w,v).mean() for v in (target,truth)])
    before = quality(old)
    each = {}
    for j,(p,q) in enumerate(zip(old,proposed,strict=True)):
        if p!=q:
            single = (*old[:j],q,*old[j+1:])
            each[str(j+1)] = (quality(single)-before).tolist()
    total = quality(proposed)-before
    return dict(each=each,sum=np.sum(list(each.values()),axis=0).tolist() if each else [0.,0.],
                joint=total.tolist(), base=before.tolist())


def replay(key):
    locked = HERE/f"rollout-programs-{key}.json"
    record = json.loads(locked.read_bytes())
    result = {}
    for mode,rows in record["history"].items():
        path = learn.programs(rows["self"])
        result[mode] = []
        for j,row in enumerate(rows["self"]):
            panel = learn.panels(key,("jury",j+1))
            ref = learn.reference(panel,path[j],mode)
            prop = tuple(map(tuple,row["proposal"]))
            tx = difference(panel[0],path[j],prop,ref,panel[2])
            if abs(tx["joint"][0]-(row["after"]-row["before"]))>1e-9:
                raise ArithmeticError("mismatched replay")
            result[mode].append(tx)
    return result


if __name__=="__main__":
    clock = perf_counter()
    key = 8002
    result = replay(key)
    for name,rows in result.items():
        for j,row in enumerate(rows):
            print(name,j+1,"separate",np.round(row["sum"],4),"joint",np.round(row["joint"],4),
                  "individual",np.round(list(row["each"].values()),4).tolist())
    with (HERE/f"rollout-split-{key}.json").open("x") as fd:
        json.dump(dict(measured=result,seconds=perf_counter()-clock,
                       programs=sha256((HERE/f"rollout-programs-{key}.json").read_bytes()).hexdigest()),
                  fd,allow_nan=False,separators=(",",":"))
        fd.write("\n")
