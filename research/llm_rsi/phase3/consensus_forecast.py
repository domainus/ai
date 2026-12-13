"""Public calibration and finite forecasts from new references, before any links."""
from hashlib import sha256
import json
from math import log, sqrt
from time import perf_counter

import numpy as np

from . import consensus as c, nomination as law, nomination_forecast as f
from .domain import HERE, seed

KEY = 8331
OUT = HERE/f"consensus-{KEY}.json"


def flags(cohort):
    """Fresh iid references given the locked public directions."""
    rng = np.random.default_rng(seed("nominate",KEY))
    for dirs in cohort["directions"]:
        normals = rng.standard_normal((f.REPS,c.N,law.D,len(dirs[0])))
        rank = (normals@np.asarray(dirs).T).argmax(-2)
        yield rank[:,:,0:1]==rank[:,:,1:]


def forecast():
    start = perf_counter()
    lock = f.OUT.read_bytes()
    records = np.concatenate(list(flags(json.loads(lock))))
    ref = records.sum(1)
    hist = np.stack([np.bincount(v,minlength=c.N+1) for v in ref.T])
    separate = np.asarray(law.panel())**c.K
    lower,upper = c.bounds().T
    pred = hist@np.stack([np.maximum(separate,lower),upper,separate],1)/len(ref)
    return dict(key=KEY,directions=sha256(lock).hexdigest(),flag_sha=sha256(records.tobytes()).hexdigest(),
                histogram=hist.tolist(),ideal_bounds=dict(zip(f.NAMES,pred.tolist(),strict=True)),
                radius=sqrt(.5*log(4*len(f.NAMES)/.01)/len(ref)),seconds=perf_counter()-start)


if __name__=="__main__":
    result = forecast()
    with OUT.open("x") as dst:
        print(json.dumps(result,separators=(",",":"),allow_nan=False),file=dst)
    print(result["ideal_bounds"],result["radius"],result["seconds"])
