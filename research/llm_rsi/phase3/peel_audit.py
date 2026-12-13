"""Read-only checks of all paid labels after the training paths freeze."""

from hashlib import sha256
import json

import numpy as np

from . import peel_fit as f,breed_sql as s
from .domain import seed


def audit(data):
    totals={}
    for mode in f.MODES:
        totals[mode]={}
        f.load(mode,data)
        for g,step in enumerate(data[mode]["history"],1):
            keys=set(f.PATHS)|set(f.SWAPS if g>=3 else ())
            if set(step)!=keys:
                raise ValueError("incomplete visit")
            bank=f.sql.school(seed(f.KEY,"install",g),56,f.FIT)
            for name,info in step.items():
                path=f.CACHE/f"labels-{mode}-{name}-{g}.npz"
                if sha256(path.read_bytes()).hexdigest()!=info["archive"]:
                    raise ValueError("label archive")
                with np.load(path,allow_pickle=False) as a:
                    target,count=a["target"],a["count"]
                if (f.net.digest(target,count)!=info["emitted"] or
                        target.shape!=count.shape or target.shape!=(len(f.FIT),56) or
                        not np.isfinite(count).all() or count.min()<0 or
                        info["certified"]!=np.count_nonzero(count)):
                    raise ValueError("label weights")
                if ((s.mask(target)^bank.policy)&s.mask(count>0)).any():
                    raise ArithmeticError("incorrect label")
                row=totals[mode].setdefault(name,[])
                row.append(info["certified"])
            if g==1 and len({step[k]["emitted"] for k in ("live","first","static")})!=1:
                raise ValueError("first lessons")
            if g>=3 and (step["probes"]["queries"]!=step["static"]["queries"] or
                         step["reader"]["queries"]!=step["live"]["queries"] or
                         step["one"]["emitted"]!=step["first"]["emitted"] or
                         step["zero"]["emitted"]!=step["static"]["emitted"]):
                raise ValueError("intervention")
    return totals


if __name__=="__main__":
    print(json.dumps(audit(json.loads(f.OUT.read_bytes()))))
