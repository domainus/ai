"""19A. Hold the algorithm fixed and change how it obtains examples."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from . import crew, dialect_law as law, dialects
from .domain import HERE, seed
from .market_trial import save
from .pilot import digest, measure

KEY=7501
SIZE=24
D=12
RUNGS=tuple(range(10,21,2))
LEARN=("static","first","self","norm","hybrid","trace","easy","constructed")
ZERO=np.zeros((D,D))


def transform(i):
    return dialects.rotation(seed(KEY,"transform",i),D)


def collect(i):
    u = transform(i)
    totals = {a:ZERO.copy() for a in LEARN}
    history = {a:[ZERO] for a in LEARN}
    costs = {a:[] for a in LEARN}
    log = {a:[] for a in LEARN}
    mismatches = {a:0 for a in LEARN}
    for step in range(6):
        for j in range(6):
            k=seed(KEY,i,"practice",step,j)
            e,(p,y,_) = law.draw(k,u,(12,4,10))
            easy,(_,z,_) = law.draw(k,u,(12,4,7))
            by_field={}
            for name in LEARN:
                sample = easy if name=="easy" else e
                prior = (history[name][min(step,1)] if name=="first" else history[name][-1])
                if name in ("static","easy","constructed"):
                    prior=ZERO
                if name=="norm" or (name=="hybrid" and step==0):
                    h=law.norm_field(sample.new)
                else:
                    h=sample.new.z@(prior@sample.vector())
                tag=(name=="easy",h.tobytes())
                if tag not in by_field:
                    by_field[tag]=law.record(sample,h)
                value, work = by_field[tag]
                # Only this privileged reference sees the reserved solutions in the update.
                if name=="constructed":
                    x=sample.old.summary(p)
                    totals[name] += np.outer(sample.new.summary(y),x)/(D/4+sample.old.rho+sample.new.rho)
                elif work[0]:
                    totals[name] += sample.add(value)
                elif name=="trace":
                    totals[name] += .25*sample.add(value)
                costs[name].append((sample.cost+work).tolist())
                log[name].append([int(sample.cost[0]),int(work[0])])
                if work[0]:
                    truth=sample.new.summary(z if name=="easy" else y)
                    mismatches[name]+=int(np.linalg.norm(truth-value)>1e-6)
        for name in LEARN:
            history[name].append(law.partial(totals[name]))
    return dict(maps={a:[m.tolist() for m in (series if a=="self" else series[-1:])]
                      for a,series in history.items()},
                outcomes=log,cost=costs,alternative_statistic=mismatches)


def evaluate(task):
    i, m, maps, wrong = task
    u=transform(i)
    e,_=law.draw(seed(KEY,i,"end",m),u,(28,5,m))
    results={}
    cache={}
    fields={k:v[-1] for k,v in maps.items()}
    fields.update({f"G{j}":w for j,w in enumerate(maps["self"])})
    fields.update(oracle=u, extra=ZERO, rotated=wrong, magnitude=None)
    for name, mat in fields.items():
        h=law.norm_field(e.new) if mat is None else e.new.z@(np.asarray(mat)@e.vector())
        factor=3 if name=="extra" else 2
        k=h.tobytes(),factor
        if k not in cache:
            cache[k]=e.new.search(e.key,h,16,factor)[1].sum(0).tolist()
        results[name]=cache[k]
    return dict(source=e.cost.tolist(), results=results)


def report(rows):
    result={}
    for name in rows[0]["results"]:
        values=np.array([row["results"][name] for row in rows])
        result[name]=dict(work=values.sum(0).tolist(),passes=measure(values[:,0].tolist(),RUNGS))
    return result


if __name__=="__main__":
    lock=HERE/f"dialects-{KEY}.json"
    test=HERE/f"dialects-counts-{KEY}.json"
    if lock.exists() or test.exists():
        raise FileExistsError("spent comparison")
    crew.kernel()
    t=perf_counter()
    with ThreadPoolExecutor(6) as pool:
        lessons=list(pool.map(collect,range(SIZE)))
        record=dict(seed=KEY,schools=lessons,seconds=perf_counter()-t)
        save(lock,record)
        print("Frozen",digest(record),record["seconds"])
        cases=[(i,m,l["maps"],lessons[(i+1)%SIZE]["maps"]["self"][-1])
               for i,l in enumerate(lessons) for m in RUNGS]
        rows=list(pool.map(evaluate,cases))
    totals=report(rows)
    save(test,dict(lock=digest(record),rows=rows,summary=totals,elapsed=perf_counter()-t))
    for name,r in totals.items():
        print(name,r["work"][0],[round(x["mean"],4) for x in r["passes"].values()],
              r["passes"]["1"]["d"])
    print("Total",perf_counter()-t)
