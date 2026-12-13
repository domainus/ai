"""Additional controls prompted by the 27D independent challenge, before client reset."""
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

import torch as T

from . import split_fit as f, split_graph as s, split_judge as v
from .domain import HERE

OUT = HERE/f"split-controls-{f.KEY}.json"
GRID = [c*3 for c in ("C4","D4","E4","F4","G4","H4")]


def unlabelled(key,data):
    # Reallocate the 48 judge-selection boards per world over the four steps.
    tables = []
    for i,j in enumerate(data.ideal.numpy()):
        (x,z,a,_),_ = s.episode((key,"extra",i),j,s.N//v.FIT)
        d = a.sum(-1).reshape(len(x),s.K,s.M)
        y = ((d-d.mean(-1,keepdims=True)).reshape(len(x),1,-1)@z)[:,0]
        tables.append(T.from_numpy(x.T@y))
    return replace(data,ideal=T.stack(tables))


def run():
    started = perf_counter()
    init = f.Edit(s.initial())
    states = dict.fromkeys(("degree","grid_blind","grid_strong"),init)
    book = {name:[] for name in states}
    for g in range(v.STEPS):
        key = f.KEY,g
        cal = v.school((key,"probe"))
        ids = [(key,"fit",i) for i in range(v.FIT)]
        drills = [v.school(k) for k in ids]
        jury = v.school((key,"jury"),s.t.P)
        judges = {mode:v.reference(key,jury,mode) for mode in f.MODES}
        for name in ("grid_strong","grid_blind","degree"):
            start = perf_counter()
            student = states[name]
            if name=="degree":
                code,score,mode = v.NONE,{},"direct"
                data = [unlabelled(k,d) for k,d in zip(ids,drills,strict=True)]
            else:
                mode = name.split("_")[1]
                codes = [student.code,v.DEFAULT,v.NONE]+GRID
                code,score = v.select(cal,student.theta,codes,mode)
                data = drills
            new,scores = f.advance(student,data,student.theta,code,mode)
            goal = judges.get(mode,judges["blind"])
            delta = s.program(jury.lesson,new.theta)-s.program(jury.lesson,student.theta)
            margin = (delta*goal).sum((-1,-2))
            if not T.isfinite(margin).all():
                raise ArithmeticError("jury")
            if margin.sum()>0:
                states[name] = new
            book[name].append(dict(**states[name].summary(),selected=code,grades=score,
                                   trial=scores,gain=margin.tolist(),keep=bool(margin.sum()>0),
                                   seconds=perf_counter()-start))
        print(g+1,{k:row[-1]["code"] for k,row in book.items()},flush=True)
    return dict(key=f.KEY,lock=sha256(f.OUT.read_bytes()).hexdigest(),
                history=book,seconds=perf_counter()-started)


if __name__=="__main__":
    values = run()
    with OUT.open("x") as dst:
        print(json.dumps(values,separators=(",",":"),allow_nan=False),file=dst)
