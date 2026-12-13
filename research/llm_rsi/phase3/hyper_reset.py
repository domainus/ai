"""33A. Train every solver on fresh sources before giving it a fresh network."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import belief, clinic, curator as c, curator_reset as cr, hyper as h, hyper_fit as f
from .domain import HERE, seed

KEY, COUNT = 8904, 48
WIDTHS = (16,24,32,40,48,56,64)
SITES = 24
OUT = HERE/f"hyper-reset-{KEY}.json"


def codebook(fit):
    terms = [h.BASE]+sum(fit["menus"],[])
    codes = {"G0":f.pad([.32],len(terms))}
    for m,history in fit["results"].items():
        for g,row in enumerate(history,1):
            for arm,item in row.items():
                if arm=="live" or g==f.K or arm in f.SWAPS:
                    codes[f"{m}/{arm}/{g}"] = f.pad(item["coeff"],len(terms))
    return terms,codes


def learned(key, terms, codes, i):
    task,receipt = h.episode((key,"reset"),p=256,active=(12,24,48)[i%3],support=16,check=0)
    page = task.compile(terms)
    weights = {k:page.fit(v) for k,v in codes.items()}
    weights["untrained"] = np.ones_like(task.truth)
    weights["oracle"] = task.truth
    weights["threshold"] = 1+1.5*h.design(["YB6"],*task.features)[:,0]
    return weights,receipt


def search(graph, scores, noise, cap):
    # Keep the same message computation for every treatment.
    raw = belief.beliefs(graph,scores)
    path, work = belief.search(graph,raw[:,None]+noise,True,cap)
    good = (path[:,:,0]>=0)
    if not np.array_equal(good,c.network.approved(graph,path)):
        raise ArithmeticError("illegal accept")
    return good.sum(1),work.sum(1)


def client(key, weights):
    rng = np.random.default_rng(seed("hyper-transfer",key))
    reports = c.stream(("hyper-client",key),1,384,64)
    names = list(weights)+["long"]
    cols = [c.unit(reports.combine(h.expand(w)))[0] for w in weights.values()]
    goal = cols[names.index("oracle")]
    models = np.stack(cols,axis=1)
    hits = np.empty((len(names),len(WIDTHS)),int)
    work = np.zeros(len(names),int)
    for j,width in enumerate(WIDTHS):
        x = rng.standard_normal((1,SITES,width,64),dtype=np.float32)
        desired = (x@goal).argmax(2)
        graph = c.network.draw(rng,desired,width,.945*width**(-2/(SITES-1)))
        noise = .15*rng.standard_normal((1,16,SITES,width),dtype=np.float32)
        scores = (x[0]@models).transpose(2,0,1)
        for k in range(0,len(cols),4):
            a = scores[k:k+4]
            h0,cost = search(np.repeat(graph,len(a),axis=0),a,noise,c.CAP)
            hits[k:k+len(a),j] = h0
            work[k:k+len(a)] += cost
        h1,cost = search(graph,scores[:1],noise,2*c.CAP)
        hits[-1,j] = h1[0]
        work[-1] += cost[0]
    return {k:(hits[i],work[i],float(goal@cols[i if k!="long" else 0])) for i,k in enumerate(names)}


def summarize(rows):
    data = {}
    for k in rows[0]:
        h0,work,cos = zip(*(r[k] for r in rows),strict=True)
        hits = np.stack(h0,axis=1)
        data[k] = dict(**clinic.summarize(WIDTHS,hits),valid=hits.tolist(),
                       work=int(sum(work)),cosine=list(cos))
    return data


def audit(mode,cells):
    path = ["G0"]+[f"{mode}/live/{i}" for i in range(1,f.K+1)]
    keys = (*f.ARMS[1:],"batch_fixed","batch_natural","single")
    rivals = ["G0","untrained","long","threshold"]+[f"{mode}/{arm}/{f.K}" for arm in keys]
    swaps = {g:[f"{mode}/{arm}/{g}" for arm in f.SWAPS] for g in range(3,f.K+1)}
    return cr.measure(cells,path,rivals,swaps)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    raw = f.OUT.read_bytes()
    fit = json.loads(raw)
    for name,digest in fit["sources"].items():
        if sha256((HERE/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("source mismatch "+name)
    terms,codes = codebook(fit)
    rows,receipts = [],[]
    for i in range(COUNT):
        key = KEY,i
        weights,receipt = learned(key,terms,codes,i)
        rows.append(client(key,weights))
        receipts.append(receipt)
        if (i+1)%8==0:
            print(i+1,round(perf_counter()-start,2),flush=True)
    cells = summarize(rows)
    screens = {m:audit(m,cells) for m in fit["results"]}
    print(screens)
    results = dict(key=KEY,fit=sha256(raw).hexdigest(),clients=cells,screens=screens,
                   practice=receipts,seconds=perf_counter()-start)
    with OUT.open("x") as out:
        print(json.dumps(results,allow_nan=False,separators=(",",":")),file=out)


if __name__=="__main__":
    main()
