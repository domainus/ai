"""Prospective one-seed public handoff test with two independent practice rooms."""

from time import perf_counter

import numpy as np

from . import heir as h

a = h.shared.a
q,s,e = a.q,a.s,a.e
SOURCE,CHILD,RESET,CAL,DEPLOY = KEYS = [9163,9164,9165,9166,9167]


def path(mode):
    return q.HERE/f"heir-{mode}-{SOURCE}.json"


def screen(scores,books):
    pooled = a.combine(scores)
    def acc(name):
        return np.asarray(pooled[name]["hit"])
    def precision(name):
        return float(np.mean([school[name]["precision"] for school in books.values()]))
    def beats(group,minimum):
        return all((acc("g6")-acc(k)>=minimum).all() for k in group)
    trajectory = np.stack([acc(k) for k in h.LEVELS])
    record = trajectory[1:]-np.maximum.accumulate(trajectory,axis=0)[:-1]
    gains = (record[:,0]>=.002)&(record[:,1]>0)
    gates = dict(
        growth=bool(gains.sum()>=3 and gains[-2:].any() and (np.diff(trajectory,axis=0)>=-.01).all()),
        win=beats(h.CONTROLS,[.02,.01,.005]),
        rewrite=beats(h.CUTS,[.005,0,0]),
        width=pooled["g6"]["d"]>max(pooled[k]["d"] for k in h.CONTROLS),
        safe=all(pooled[k]["max_gap"]<=.15 and pooled[k]["false"]<=.12 for k in h.LEVELS),
        lessons=precision("g6")>=.89 and precision("g6")>precision("g0"))
    forecasts = dict(signal=bool(acc("g6")[0]>acc("g0")[0]+.01),
                     contract=bool(abs(acc("g6")[0]-acc("g0")[0])<
                                   abs(acc("direct")[0]-acc("direct0")[0])),
                     cheap=bool(acc("local")[0]>=acc("g6")[0]-.01))
    return dict(stats=pooled,forecast=forecasts,gates=gates,passed=all(gates.values()))


def run(inputs,source,child,reset,cases,cal,mode):
    start = perf_counter()
    data,base = h.observe(source,SOURCE,s.EPS[mode])
    later,school = h.observe(child,CHILD,s.EPS[mode])
    parents,record = h.source([m for m,_ in source],data)
    mid = perf_counter()
    programs,logs = h.inherit([m for m,_ in child],later,parents)
    sent = perf_counter()
    scores,books,seconds = a.assess(programs,reset,inputs,cases,cal)
    verdict = screen(scores,books)
    # Rebuild each pseudo-label book, calibration and sampled deployment rows.
    for j,(m,y) in enumerate(reset):
        for name,tape in programs.items():
            model,i,z = a.transmit(m,tape)
            assert books[str(j)][name]==a.lesson(m,y,model,i,z)
            v = e.normalized(inputs[0],model.context),e.normalized(inputs[1],model.terms)
            w = e.calibrate(cal,model,v)
            for k in (["g0","extra"] if name=="g0" else [name]):
                item = scores[str(j)][k]
                np.testing.assert_allclose(item["calibration"],w,atol=1.e-10,rtol=0)
                h.shared.glossary_check.deployment(item,str(j)+k,model,inputs,k=="extra",cases)
    code = {**a.code(),**{name:q.enc.digest(q.HERE/name) for name in
                            ("cascade_shared.py","heir.py","heir_trial.py","HEIR.md")}}
    print(mode,verdict["gates"],verdict["forecast"],flush=True)
    return dict(mode=mode,code=code,keys=KEYS,source=base,child=school,history=record,pupils=logs,
                programs={k:v[0].tolist() for k,v in programs.items()},
                scores=scores,books=books,result=verdict,writer_seconds=seconds,
                source_seconds=mid-start,child_seconds=sent-mid,total_seconds=perf_counter()-start)


if __name__=="__main__":
    if any(path(mode).exists() for mode in s.EPS):
        raise FileExistsError("completed run")
    inputs = a.t.inputs()
    source = a.group(inputs,[0,1],SOURCE)
    child = a.group(inputs,[2,3],CHILD)
    reset = a.group(inputs,[5,6],RESET)
    cal = e.panel(inputs[0],CAL,e.N_CAL,4,1)
    cases = e.panel(inputs[0],DEPLOY,q.VENDORS,7,64)
    for mode in s.EPS:
        q.write(path(mode),run(inputs,source,child,reset,cases,cal,mode))
