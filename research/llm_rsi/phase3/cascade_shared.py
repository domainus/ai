"""40B. Fit one shared check on data from all six depths of a public graph."""

import json
from time import perf_counter

import numpy as np

from . import cascade_trial as a, glossary_check
from .scope_validate import unpack

c,f,q,s,e = a.c,a.fit,a.q,a.s,a.e


def bank(rooms, observations, policy=None):
    """A trajectory through training graphs. Every fit has all the recorded replies."""
    state = [m.start for m in rooms]
    target = np.concatenate([y for _,y in observations])
    x,rows = [],[]
    for g in range(f.STEPS):
        v = [c.inspect(m,z) for m,z in zip(rooms,state,strict=True)]
        x.append(np.vstack([r[i] for r,(i,_) in zip(v,observations,strict=True)]))
        w = policy[g] if policy is not None else f.fit(x[-1],target)
        rows.append(w)
        state = [r@w for r in v]
    return rows,np.vstack(x),np.tile(target,f.STEPS)


def tie(rooms,observations):
    """Share all parameters. Fit on the full trajectory, then also try self-rollout."""
    full,x,y = bank(rooms,observations)
    tied = [f.fit(x,y)]*f.STEPS
    _,x2,y2 = bank(rooms,observations,tied)
    return dict(once=full[:1],repeat=full[:1]*f.STEPS,tied=tied,
                second=[f.fit(x2,y2)]*f.STEPS,init=full[:1]+tied[1:],
                batch=full)


def labels(books):
    return [(np.array(b["indices"]),unpack(b,"bits").astype(bool)) for b in books]


def fixed_only(rooms,observations):
    """A single fit without any derived graph evidence, on the same questions."""
    x = np.vstack([np.c_[np.ones(len(i)),m.static[i]]
                   for m,(i,_) in zip(rooms,observations,strict=True)])
    y = np.concatenate([v for _,v in observations])
    return [np.r_[f.fit(x,y),np.zeros(12)]]


def codes(rooms,logs):
    programs = {}
    for arm in ("random","live"):
        data = labels(logs[arm]["books"])
        pack = tie(rooms,data)
        for name,tape in pack.items():
            if name=="batch" or (arm=="random" and name in ("once","repeat")):
                continue  # already scored
            programs[name+"_"+arm] = tape
        programs["static_"+arm] = fixed_only(rooms,data)
    return programs


def run(mode,inputs,source,reset,cases,cal):
    start = perf_counter()
    old = json.loads(a.path(mode).read_bytes())
    assert old["code"]==a.code() and old["mode"]==mode
    programs = codes([m for m,_ in source],old["logs"])
    trained = perf_counter()
    scores,books,seconds = a.assess(programs,reset,inputs,cases,cal)
    # Check fitted books against their recorded outcomes and spot-check deployment.
    for j,(m,y) in enumerate(reset):
        for arm,tape in programs.items():
            model,i,z = a.transmit(m,tape)
            assert books[str(j)][arm]==a.lesson(m,y,model,i,z)
            item = scores[str(j)][arm]
            glossary_check.deployment(item,arm,model,inputs,False,cases)
    return dict(mode=mode,keys=a.KEYS,base=q.enc.digest(a.path(mode)),
                code=q.enc.digest(q.HERE/"cascade_shared.py"),
                programs={k:np.asarray(p).tolist() for k,p in programs.items()},
                learn_seconds=trained-start,books=books,scores=scores,writer_seconds=seconds,
                stats=a.combine(scores),total_seconds=perf_counter()-start)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    inputs = a.t.inputs()
    source = a.group(inputs,[0,1],a.SOURCE)
    reset = a.group(inputs,[5,6],a.RESET)
    cases = e.panel(inputs[0],a.DEPLOY,q.VENDORS,7,64)
    cal = e.panel(inputs[0],a.CAL,e.N_CAL,4,1)
    for mode in s.EPS:
        item = run(mode,inputs,source,reset,cases,cal)
        q.write(q.HERE/f"cascade-shared-{mode}-{a.SOURCE}.json",item)
        print(mode,{k:round(v["hit"][0],4) for k,v in item["stats"].items()})
