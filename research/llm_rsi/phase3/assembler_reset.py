"""Erase all compiler data and practice. Allocate new Qwen menus and client worlds."""
from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import assembler as a, assembler_fit as f, twins as t, twins_learn as c, twins_transfer as u
from .domain import HERE, seed
from .offspring import start

KEY, COUNT, BANKS = 8212,64,8
OUT = HERE/f"assembly-reset-{KEY}.json"
CONTROL = ("init","unprojected","fixed","projection","dynamic","tuned","simulator","direct","long")
BASELINES = CONTROL+f.LINEAGES[1:]


def controls():
    # The fixed comparison isolates only the residual projection.
    qwen = np.repeat(a.BASE[1:2],t.WAVES,axis=0)
    return {"init":("model",a.INIT,None,True),
            "unprojected":("model",a.INIT,None,False),
            "fixed":("model",a.INIT,qwen,False),
            "projection":("model",a.INIT,qwen,True),
            "dynamic":("model",a.INIT,a.BASE[[0,0,1,1,2,2]],True),
            "tuned":("model",a.INIT,a.ORACLE,True)}


def registry(data):
    jobs,lookup,ids = [],{},{}
    def insert(key,job):
        m,p,d,v = job
        tag = m,p.tobytes(),None if d is None else d.tobytes(),v
        if tag not in lookup:
            lookup[tag] = len(jobs)
            jobs.append(job)
        ids[key] = lookup[tag]
    for name,spec in controls().items():
        insert(name,spec)
    insert("simulator",("model",np.array(data["simulator"][-1]["weights"]),None,True))
    for mode,history in data["history"].items():
        for step,row in enumerate(history,1):
            for arm,entry in row.items():
                kind = "random" if arm=="random" else "model"
                insert(f"{mode}.{step}.{arm}",(kind,np.array(entry["weights"]),None,True))
    return jobs,ids


def caps(name):
    per = f.STEPS*2*(f.WORLDS+f.VALID)*u.PRACTICE//COUNT
    extra = {"direct":u.PRACTICE,"long":per}.get(name,0)
    base,r = divmod(extra//u.STARTS,len(u.WIDTHS))
    return [u.CAP+base+int(i<r) for i in range(len(u.WIDTHS))]


def deploy(key,jobs,ids,menus):
    matrices,worlds,receipts,settings = [],[],[],[]
    for i in range(COUNT):
        name = (key,"reset",i)
        j = t.law(name)
        stream = c.practice(name,j,0)
        choices = menus[i%BANKS]
        row = [a.run(theta,choices[m],stream,rule,project) for m,theta,rule,project in jobs]
        matrices.append(np.stack([r.matrix for r in row]))
        worlds.append(j)
        receipts.append(np.stack([r.counts for r in row]))
        settings.append(np.stack([r.schedule for r in row]))
        if (i+1)%8==0:
            print("client",i+1,"programs",len(jobs),flush=True)
    rng = np.random.default_rng(seed("assemble-reset",key))
    cut = len(u.WIDTHS)
    x = t.direction(rng.standard_normal((COUNT,cut+c.PROBES,t.D),dtype=np.float32))
    goals = c.predict(x,np.stack(worlds))
    data = u.client(key,goals)
    def report(m,label="normal"):
        w = c.predict(x,m)
        cosine = (goals[:,cut:]*w[:,cut:]).sum(-1).mean(1)
        return dict(**u.attempts(data,w,caps(label)),cosine=cosine.tolist())
    stack = np.stack(matrices,axis=1)
    metrics = [report(m) for m in stack]
    init = stack[ids["init"]]
    for extra,b in (("direct",np.zeros_like(init)),("long",init)):
        ids[extra] = len(metrics)
        metrics.append(report(b,extra))
    return dict(ids=ids,metrics=metrics,work=np.sum(receipts,axis=0).tolist(),
                settings=np.mean(settings,axis=0).tolist())


def screen(data,mode):
    ids,results = data["ids"],data["metrics"]
    def get(g,name="self"):
        return results[ids[name if name in CONTROL else f"{mode}.{g}.{name}"]]
    def wins(a,b):
        return bool((u.units(a)[:2]>u.units(b)[:2]).all())
    last = get(0,"init")
    growth,productive = [],[]
    for g in range(1,f.STEPS+1):
        entry = get(g)
        if wins(entry,last):
            growth.append(g)
            if g>2 and all(wins(entry,get(g,m)) for m in ("fork_static","fork_first")):
                productive.append(g)
        last = entry
    controls = [get(f.STEPS,m) for m in BASELINES]
    delta = u.units(last)-np.max([u.units(p) for p in controls],axis=0)
    denominator = np.array([COUNT*len(u.WIDTHS)*comb(u.STARTS,k) for k in (1,4,16)])
    d = max(p["depth"][0] for p in controls)
    passed = (len(growth)>=3 and len(productive)>=2 and (50*delta[:2]>=denominator[:2]).all()
              and delta[2]>=0 and last["depth"][0]>d)
    return dict(growth=growth,productive=productive,gains=(delta/denominator).tolist(),
                depth=last["depth"][0],control_depth=d,passed=bool(passed))


def main():
    origin = perf_counter()
    lock = f.OUT.read_bytes()
    book = json.loads(lock)
    jobs,ids = registry(book)
    data = start(["ASSEMBLER.md"])
    writer = c.Writer()
    tape = [writer.propose((KEY,g),g%f.STEPS) for g in range(BANKS)]
    menus = [f.menu(KEY,g,x) for g,x in enumerate(tape)]
    data.update(deploy(KEY,jobs,ids,menus))
    checks = {m:screen(data,m) for m in f.MODES}
    data.update(key=KEY,tape=tape,setup=writer.setup,checks=checks,
                caps={m:caps(m) for m in ("normal","direct","long")},
                lock=sha256(lock).hexdigest(),seconds=perf_counter()-origin)
    print(checks)
    with OUT.open("x") as dst:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=dst)


if __name__=="__main__":
    main()
