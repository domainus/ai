"""Calibrate a teacher strength and save it before measuring actual ranking errors."""
from hashlib import sha256
import json
from time import perf_counter
import sys

import numpy as np

from . import rotation as r
from .domain import HERE, seed

FIT, TEST = 8201, 8202
LOCK, RESULTS = HERE/"rotation-8201.json",HERE/"rotation-8202.json"


def fit():
    rows = []
    for i,pair in enumerate(r.PAIRS):
        rng = np.random.default_rng(seed("rotate-fit",FIT,i))
        u = r.sample(rng,pair,r.N)
        c = [r.cutoff(u,pair[2],a) for a in r.TARGETS]
        rows.append(dict(pair=pair,exact=u.tolist(),teacher=c))
        print(pair,c,(u>0).mean(),flush=True)
    return dict(key=FIT,rows=rows,targets=r.TARGETS)


def test():
    lock = LOCK.read_bytes()
    plan = json.loads(lock)
    total = []
    for i,row in enumerate(plan["rows"]):
        measurements = []
        for j,c in enumerate(row["teacher"]):
            rng = np.random.default_rng(seed("rotate-test",TEST,i,j))
            z = r.sample(rng,row["pair"],r.N,c)
            hits = int((z[:,0]*z[:,1]>0).sum())
            measurements.append(dict(teacher=c,hits=hits,samples=z.tolist()))
        total.append(measurements)
        print(row["pair"],[m["hits"] for m in measurements],flush=True)
    return dict(key=TEST,lock=sha256(lock).hexdigest(),table=total,score=score(total))


def score(table):
    votes = np.array([[m["hits"] for m in row] for row in table])
    rate = votes/r.N
    size = len(r.PAIRS)*len(r.TARGETS)
    bound = 3*np.sqrt(np.log(4*size/.01)/(8*r.N))
    difference = float(abs(rate-r.TARGETS).max())
    clear = (rate[:,0]<.8).all() and (rate[:,-1]>.8).all()
    return dict(tolerance=float(bound),max_error=difference,
                passed=bool(clear and difference<=bound))


def recount():
    raw = LOCK.read_bytes()
    plan = json.loads(raw)
    result = json.loads(RESULTS.read_bytes())
    if (result["lock"]!=sha256(raw).hexdigest() or plan["targets"]!=list(r.TARGETS)
            or result["score"]!=score(result["table"])):
        raise ValueError("wrong lock or report")
    means = []
    for pair,row,cells in zip(r.PAIRS,plan["rows"],result["table"],strict=True):
        u = np.array(row["exact"])
        if tuple(row["pair"])!=pair or u.shape!=(r.N,):
            raise ValueError("wrong comparison")
        line = [u.mean()]
        for p,c,cell in zip(r.TARGETS,row["teacher"],cells,strict=True):
            a = np.array(cell["samples"])
            if (a.shape!=(r.N,2) or not np.isfinite(a).all() or (a==0).any()
                    or c!=cell["teacher"] or abs(r.cutoff(u,pair[-1],p)-c)>1e-10
                    or (np.sign(a[:,0])==np.sign(a[:,1])).sum()!=cell["hits"]):
                raise ValueError("invalid score")
            line.append(a[:,0].mean())
        means.append(line)
    return np.array(means)


if __name__=="__main__":
    if sys.argv[1:] not in (["fit"],["test"]):
        raise SystemExit("fit or test")
    destination,run = (LOCK,fit) if sys.argv[1]=="fit" else (RESULTS,test)
    start = perf_counter()
    data = run()
    data.update(seconds=perf_counter()-start)
    print(data["seconds"],data.get("score"))
    with destination.open("x") as f:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f)
