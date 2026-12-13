"""Public full-dimensional intervention. No threshold table enters search or learning."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import frame as f, frame_law as law, network as net
from .domain import HERE, seed

KEY, WORLDS = 8172, 128
OUTPUT = HERE/f"frame-trial-{KEY}.json"


def count(path,truth,steps):
    valid = (path[:,0]>=0)
    exact = (path==truth).all(-1)
    return dict(reported=int(valid.sum()),exact=int(exact.sum()),branches=int(steps.sum()))


def episode(key,size=law.COUNT,waves=law.WAVES):
    rng = np.random.default_rng(seed("frame-trial",key))
    rotation = f.world(rng)
    teachers = {arm:f.Paired() for arm in ("live","static")}
    log = []
    for t in range(waves+1):
        x = f.unit(rng.standard_normal((size,f.D)))
        y = x@rotation
        # Scores for the batch must be committed before the instrument problems.
        estimates = {arm:m.predict(x) for arm,m in teachers.items()}
        fields = rng.standard_normal((size,f.SITES*f.WIDTH,f.D))
        def scores(direction):
            return (fields@direction[...,None]).reshape(size,f.SITES,f.WIDTH)
        truth = scores(y).argmax(-1)
        board = net.draw(rng,truth,f.WIDTH,f.DENSITY)
        actions = dict(estimates)
        if t<waves:
            actions["initial"] = x
        results = {name:f.search(board,scores(pred)) for name,pred in actions.items()}
        record = {name:count(p,truth,c) for name,(p,c) in results.items()}
        for arm,m in teachers.items():
            record[arm]["planes"] = m.pairs
            if t<waves:
                path,_ = results["initial" if arm=="static" else "live"]
                keep = (path==truth).all(-1)
                # The service returns only the solved directions, never a near miss.
                m.fit(x[keep],y[keep])
                if m.pairs!=min(f.D//2,record[arm]["planes"]+int(keep.sum())):
                    raise ArithmeticError("unexpected residual dimension")
        log.append(record)
    return log


def assess(logs,forecast):
    summary = {}
    for arm in ("live","static"):
        curve = []
        for g,pred in enumerate(forecast["lower"][arm]):
            rows = [log[g][arm] for log in logs]
            exact = sum(row["exact"] for row in rows)
            reports = sum(row["reported"] for row in rows)
            n = len(rows)*law.COUNT
            curve.append(dict(accuracy=exact/n,excess=(reports-exact)/n,
                              planes=float(np.mean([row["planes"] for row in rows])),
                              complete=sum(2*r["planes"]==f.D for r in rows)/len(rows),
                              predicted=pred["success"]))
        summary[arm] = curve
    error = np.array([abs(x["accuracy"]-x["predicted"]) for a in summary.values() for x in a])
    live,static = summary["live"],summary["static"]
    growth = int((np.diff([row["accuracy"] for row in live])>0).sum())
    separation = live[-1]["accuracy"]-static[-1]["accuracy"]
    result = bool(error.max()<=.10 and error.mean()<=.04 and growth==law.WAVES
                  and separation>=.50 and live[-1]["complete"]>=.80)
    return dict(curves=summary,mae=float(error.mean()),max_error=float(error.max()),
                growth=growth,separation=separation,held=result)


def main():
    now = perf_counter()
    locked = law.OUTPUT.read_bytes()
    samples = [episode((KEY,i)) for i in range(WORLDS)]
    summary = assess(samples,json.loads(locked))
    record = dict(key=KEY,n=WORLDS,sha256=sha256(locked).hexdigest(),rows=samples,
                  seconds=perf_counter()-now,**summary)
    with OUTPUT.open("x") as dest:
        print(json.dumps(record,allow_nan=False,separators=(",",":")),file=dest)
    print(json.dumps(summary,allow_nan=False))


if __name__=="__main__":
    main()
