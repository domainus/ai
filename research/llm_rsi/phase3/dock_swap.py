"""52C. Post-hoc falsifiers for the meaning of a teacher's reset gain."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from . import dock as d, dock_train as t, dock_trial as trial, warehouse as wh
from .domain import HERE

TEACHER = "dock-9345.json"
CAL, BOOK, TEST = 9346, 9347, 9348
NAMES = ("g6","early","alarm","both")
MODES = ("strong","blind")


def updates(record, mode, key):
    weights = {a:torch.tensor(record[mode]["writers"][a], dtype=torch.float64) for a in NAMES}
    w = t.initial(key)
    u, m, log = t.collect(t.batch(key, 2*t.EXAMPLES*t.GROUPS), key, w, mode=="strong")
    return w, {a:t.delta(u,m,v) for a,v in weights.items()}, log


def make(record, mode):
    _, old, dev = updates(record, mode, CAL)
    w, own, new = updates(record, mode, BOOK)
    models = {}
    audit = {}
    for name in NAMES:
        # Averaging before the lookup removes the recipient from every term.
        mean = t.STEP*F.normalize(old[name].mean(0),dim=0)
        perm = own[name].roll(len(w)//2, dims=0)
        u = own[name]
        for rule,step in (("own",u),("perm",perm),("fixed",mean)):
            models[f"{name}_{rule}"] = (w+step).numpy()
        audit[name] = {"mean":mean.tolist(), "cos":F.cosine_similarity(mean[None],u).tolist(),
                       "recipient_swap":F.cosine_similarity(u,perm).tolist()}
    return models, dict(estimate=dev, fresh=new, directions=audit)


def assess(tasks, raw, n, models, checked):
    # Preserve 52B's rollout key for common random numbers on new jobs.
    return {k:trial.measure(tasks,raw,n,k,v,checked) for k,v in models.items()}


def summary(rows):
    return {k:dict(mean=np.mean([v[k]["rates"] for v in rows.values()],axis=0).tolist(),
                   star=[max([int(n) for n,v in rows.items() if v[k]["rates"][i]>=.5],default=0)
                         for i in range(3)],
                   successful=sum(sum(j*q for j,q in enumerate(v[k]["hist"])) for v in rows.values()))
            for k in next(iter(rows.values()))}


def check():
    record = json.loads((HERE/TEACHER).read_bytes())
    for x,s in record["sources"].items():
        if sha256((HERE/x).read_bytes()).hexdigest()!=s:
            raise ValueError("expected 52B version")
    start = perf_counter()
    solvers = {}
    out = dict(keys=[CAL,BOOK,TEST], trials=trial.TRIES, panel=trial.PANEL)
    for mode in MODES:
        models, out[mode] = make(record, mode)
        solvers.update({mode+"_"+a:w for a,w in models.items()})
    center = t.initial(BOOK).numpy()
    solvers["no_update"] = center
    for gain in (1,3,10,30):
        solvers["air"+str(gain)] = gain*np.broadcast_to(np.array([1.,0.,-1.]+[0.]*13),center.shape)
        solvers["sharp"+str(gain)] = gain*center
    rows = {}
    jobs = {}
    for n in trial.DEPTHS:
        h = min(n*3,64)
        raw, order, _ = wh.generate(TEST, trial.PANEL, n, h, 5, 2*h//5)
        tasks = wh.unpack(raw)
        for job,word in zip(tasks,order):
            job.prefix(word)
        checked = [set() for _ in tasks]
        rows[n] = assess(tasks,raw,n,solvers,checked)
        jobs[n] = sha256(raw.tobytes()).hexdigest()
        print(n,len(rows[n]),sum(map(len,checked)))
    out.update(rows=rows, jobs=jobs, totals=summary(rows), seconds=perf_counter()-start)
    out["sources"] = {x:sha256((HERE/x).read_bytes()).hexdigest() for x in (TEACHER,"dock_swap.py")}
    with (HERE/f"dock-swap-{TEST}.json").open("x") as f:
        print(json.dumps(out,allow_nan=False,separators=(",",":")),file=f)


if __name__ == "__main__":
    torch.set_num_threads(1)
    d.native()
    wh.native()
    check()
