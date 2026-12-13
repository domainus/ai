"""Post hoc public action-space stress test. No learning or promotion."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import effect_reset as r, effect_bound as bound, tutor_effect as fx
from .domain import HERE, seed

OUT=HERE/"effect-range-9033.json"
N=384


def unpack(rows,n):
    a=np.zeros((len(rows),n),bool)
    np.put_along_axis(a,np.array(rows),True,axis=1)
    return a


def audit(mode,raw):
    """The 69 tested sets, random new teachers and direct recipient configurations."""
    program=fx.source("builder")
    exam=fx.source("exam")
    panels={}
    for i in range(r.COUNT):
        pupil,book=r.school.student(seed("recipient",r.KEY,i),exam,48,12,16,6,program,mode)
        original=unpack(raw["recipients"][i],48)
        teacher=fx.interventions(seed("range",i),1,48,8,m=N)[0]
        changes=pupil.revise(teacher)
        choices=fx.interventions(seed("free",i),1,48,12,m=N)[0]
        # Include the incumbent, pristine recommendations, plus direct coordinate search.
        groups=dict(reached=original,tested=pupil.x,teachers=changes,free=choices)
        cuts=np.cumsum([len(z) for z in groups.values()])[:-1]
        masks=np.vstack(list(groups.values()))
        rows=[]
        for k in r.LADDER:
            s,key,h,d=r.installation(i,k)
            ws=r.school.portfolio(s,book,seed(key,"try"),mode)
            action=ws.apply(masks)
            missing=s.client[None]&~action[...,None]
            rows.append((((h^d)[None,:,None]&missing)==0).sum(1))
        results=np.stack(rows,axis=1)
        for name,part in zip(groups,np.split(results,cuts),strict=True):
            panels.setdefault(name,[]).append(part)
    panels={k:np.stack(v,axis=2) for k,v in panels.items()}
    initial=np.array([[int(c,17) for c in e["hits"]] for e in raw["records"]["recipient"]])
    if not np.array_equal(panels["reached"].reshape(len(initial),-1),initial):
        raise ArithmeticError("recipient replay mismatch")
    out={}
    for name,counts in panels.items():
        out[name]=dict(count=len(counts),sha256=sha256(counts.astype("u1").tobytes()).hexdigest(),
                       best=[str(bound.envelope(counts,k)[1]) for k in (1,4,16)])
    return out


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    t=perf_counter()
    data={mode:audit(mode,json.loads(p.read_bytes())) for mode,p in r.PATHS.items()}
    with OUT.open("x") as f:
        print(json.dumps(dict(data=data,seconds=perf_counter()-t),indent=2),file=f)


if __name__=="__main__":
    main()
