"""Post-hoc check of how many extra branches match the learned G6 outcomes."""
from hashlib import sha256
import json

import numpy as np

from . import assembler as a, assembler_fit as f, assembler_reset as b
from . import twins as t, twins_learn as c, twins_transfer as u
from .domain import HERE, seed

OUT = HERE/f"assembly-cost-{b.KEY}.json"


def until_success(data,w):
    fields,graphs,_,noises = data
    limits = b.caps("long")
    rows = []
    for i,(m,cap) in enumerate(zip(u.WIDTHS,limits,strict=True)):
        scores = (fields[i]@w[:,i,:,None]).reshape(len(w),1,u.SITES,m)
        order = np.argsort(-(scores+noises[i]),axis=-1,kind="stable")
        path,cost = u.network.solve(graphs[i],order,np.zeros((len(w),u.STARTS,u.SITES),np.int32),cap)
        rows.append(np.where(path[:,:,0]>=0,cost,0))
    return np.stack(rows)


def ceilings(original):
    # Reconstruct only G0, sharing its exact original proposals.
    key = original["key"]
    menus = [f.menu(key,g,x)["model"] for g,x in enumerate(original["tape"])]
    worlds,states = [],[]
    for i in range(b.COUNT):
        name = (key,"reset",i)
        j = t.law(name)
        worlds.append(j)
        states.append(a.run(a.INIT,menus[i%b.BANKS],c.practice(name,j,0)).matrix)
    rng = np.random.default_rng(seed("assemble-reset",key))
    x = t.direction(rng.standard_normal((b.COUNT,len(u.WIDTHS)+c.PROBES,t.D),dtype=np.float32))
    data = u.client(key,c.predict(x,np.stack(worlds)))
    return until_success(data,c.predict(x,np.stack(states)))


def match(original,steps):
    def result(name):
        return original["metrics"][original["ids"][name]]
    def hits(limit):
        return ((steps>0)&(steps<=limit)).sum(-1).tolist()
    if (hits(u.CAP)!=result("init")["valid"] or
            hits(np.array(b.caps("long"))[:,None,None])!=result("long")["valid"]):
        raise ValueError("inconsistent G0 path")
    rows = {}
    caps = range(u.CAP,min(b.caps("long"))+1)
    for name in ("peer.6.self","exact.6.self","split.6.self","tuned"):
        goal = u.units(result(name))
        unmet = np.ones(3,bool)
        triplet = [None]*3
        for cap in caps:
            need = u.units({"valid":hits(cap)})>=goal
            for j in np.flatnonzero(need&unmet):
                triplet[j] = cap
            unmet &= ~need
            if not unmet.any():
                break
        rows[name] = triplet
    return rows


if __name__=="__main__":
    raw = b.OUT.read_bytes()
    original = json.loads(raw)
    steps = ceilings(original)
    table = match(original,steps)
    print(table)
    data = dict(first_match=table,path=steps.tolist(),lock=sha256(raw).hexdigest())
    with OUT.open("x") as dst:
        print(json.dumps(data,separators=(",",":")),file=dst)
