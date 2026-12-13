"""Post-fit challenge. Audit step rejection, then give a static analyst every single feature."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import hyper as h, hyper_fit as f, hyper_reset as r
from .domain import HERE

OUT = HERE/f"hyper-challenge-{f.KEY}.json"


def rebuild(fit):
    episodes, terms, records = [], [h.BASE], {}
    for i,menu in enumerate(fit["menus"]):
        terms.extend(menu)
        for j,k in enumerate(f.STRENGTHS):
            data, receipt = h.episode((f.KEY,i,j),active=k)
            if receipt!=fit["decisions"][i]["receipts"][j]:
                raise ValueError("support drift")
            episodes.append(data)
        if i<2:
            continue
        rows = [t.compile(terms) for t in episodes]
        for mode,path in fit["results"].items():
            theta = f.pad(path[i-1]["live"]["coeff"],len(terms))
            g,H = f.derivatives(rows,theta,mode)
            for arm in ("live","swap0","swap1"):
                item = path[i][arm]
                v = np.array(item["step"])
                steps = (.03125,.0625,.125)
                gains = [f.utility(rows,theta+s*v,mode)-item["scores"][0] for s in steps]
                if abs(gains[-1]-item["scores"][1]+item["scores"][0])>2.e-12:
                    raise ValueError("score mismatch")
                records[f"{mode}/{arm}/{i+1}"] = dict(slope=float(g@v),metric=float(v@H@v),gains=gains)
    return episodes, terms, records


def choose(episodes,terms):
    rows = [e.compile(terms) for e in episodes]
    X = np.vstack([a.matrix for a in rows])
    y = np.concatenate([a.truth/.65-1 for a in rows])
    ls,_,rank,_ = np.linalg.lstsq(X,y,rcond=1.e-10)
    full = [s+"A1" for s in "XYZ"]+[s+t+v for s in "XYZ" for t in f.SCRIPT for v in "123456"]
    pool = [e.compile(full) for e in episodes]
    controls = {"least_squares":dict(features=terms,coef=ls.tolist(),rank=int(rank))}
    for mode in ("strong","blind"):
        candidates = []
        for j,word in enumerate(full):
            for value in (.2,.4,.6,.8,1.,1.25,1.5,1.75,2.,2.5,3.,4.):
                coeff = np.zeros(len(full))
                coeff[j] = value
                candidates.append((f.utility(pool,coeff,mode),word,value))
        u,word,value = max(candidates,key=lambda k:k[0])
        controls["grid_"+mode] = dict(features=[word],coef=[value],score=u)
    return controls


def reset(controls):
    rows = []
    for i in range(r.COUNT):
        key = r.KEY,i
        data, _ = h.episode((key,"reset"),p=256,active=(12,24,48)[i%3],support=16,check=0)
        w = {"G0":data.compile([h.BASE]).fit(np.array([.32])),"oracle":data.truth}
        for name,spec in controls.items():
            w[name] = data.compile(spec["features"]).fit(np.array(spec["coef"]))
        rows.append(r.client(key,w))
    return r.summarize(rows)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    clock = perf_counter()
    raw = f.OUT.read_bytes()
    episodes,terms,steps = rebuild(json.loads(raw))
    rules = choose(episodes,terms)
    print({n:(v["features"],v["coef"]) for n,v in rules.items() if n.startswith("grid")},flush=True)
    cells = reset(rules)
    print({k:x["hits"] for k,x in cells.items()})
    result = dict(fit=sha256(raw).hexdigest(),rivals=rules,steps=steps,clients=cells,
                  seconds=perf_counter()-clock)
    with OUT.open("x") as out:
        print(json.dumps(result,allow_nan=False,separators=(",",":")),file=out)


if __name__=="__main__":
    main()
