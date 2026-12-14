"""Post hoc 40C controls on precisely the same public questions. No new data."""

import json
from time import perf_counter

import numpy as np

from . import heir_trial as t

a,h,q = t.a,t.h,t.q


def expanded(m,d):
    """Match the six-view effective penalty using the first graph alone."""
    block = np.vstack([h.c.inspect(r,r.start)[i] for r,(i,_) in zip(m,d,strict=True)])
    return h.f.fit(np.tile(block,(h.K,1)),np.tile(np.concatenate([y for _,y in d]),h.K))


def local(rooms,data):
    current = h.start(rooms,data)
    blocks = []
    for _ in range(h.K):
        x,y = h.roll(rooms,data,current)
        blocks.append(x)
        current = h.learn(blocks,y)
    return current


def controls(item,source,child):
    s,d = (h.shared.labels(item[k]) for k in ("source","child"))
    m = [r for r,y in source]
    b = [r for r,y in child]
    p = [np.array(item["pupils"][f"g{g}"]["parent"]) for g in range(h.K+1)]
    start = expanded(m,s)
    x,y = h.roll(m,s,p[0])
    u,z = h.roll(m,s,p[1])
    np.testing.assert_array_equal(y,z)
    np.testing.assert_allclose(h.learn([x],y),p[1],atol=1.e-9)
    stop1 = h.learn([x]+[u]*5,y)
    def inherit(w):
        rows,label = h.roll(b,d,w)
        return h.learn([rows],label)
    return {name:[w]*h.K for name,w in dict(direct1=p[1],direct_equal=start,
            equal=inherit(start),stop1=inherit(stop1),local6=local(b,d),
            naive_equal=expanded(b,d)).items()}


def run(mode,inputs,source,child,reset,cases,cal):
    before = perf_counter()
    item = json.loads(t.path(mode).read_text())
    assert item["keys"]==t.KEYS and item["mode"]==mode
    assert all(q.enc.digest(q.HERE/k)==v for k,v in item["code"].items())
    extra = controls(item,source,child)
    scores,books,seconds = a.assess(extra,reset,inputs,cases,cal)
    for j,(m,y) in enumerate(reset):
        for name,tape in extra.items():
            model,idx,z = a.transmit(m,tape)
            assert a.lesson(m,y,model,idx,z)==books[str(j)][name]
            h.shared.glossary_check.deployment(scores[str(j)][name],str(j)+name,model,inputs,False,cases)
    out = a.combine(scores)
    print(mode,[(n,round(x["hit"][0],5),x["d"]) for n,x in out.items()])
    return dict(mode=mode,source=q.enc.digest(t.path(mode)),code=q.enc.digest(q.HERE/"heir_challenge.py"),
                weights={k:v[0].tolist() for k,v in extra.items()},scores=scores,books=books,
                stats=out,writer_seconds=seconds,total_seconds=perf_counter()-before)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    inputs = a.t.inputs()
    source,child,reset = [a.group(inputs,[i,i+1],k) for i,k in zip((0,2,5),t.KEYS[:3])]
    cal = t.e.panel(inputs[0],t.CAL,t.e.N_CAL,4,1)
    cases = t.e.panel(inputs[0],t.DEPLOY,q.VENDORS,7,64)
    for mode in t.s.EPS:
        dest = q.HERE/f"heir-challenge-{mode}-{t.SOURCE}.json"
        if dest.exists():
            raise FileExistsError(dest)
        q.write(dest,run(mode,inputs,source,child,reset,cases,cal))
