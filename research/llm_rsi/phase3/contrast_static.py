"""Dev challenge. Can a static collector spend its observations better?"""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import contrast as c, contrast_fit as fit, contrast_reset as reset
from .domain import HERE

KEY = 8703
OUT = HERE/f"direct-{KEY}.json"
LENGTHS = (5, 11, 15, 23)
BUDGET = 2*fit.STEPS*c.TRAIN
SIGMA2 = c.NOISE**2


def gather(reads, n, truth):
    """Use prefixes of the original worlds. Replicate the original diagnostic at 5."""
    groups, papers, strength = [], [], []
    for batch in range((n+c.TRAIN-1)//c.TRAIN):
        g, role = divmod(batch,2)
        data = c.classroom((fit.KEY,g,("fit","jury")[role]),truth)
        h = c.field(data.bank,{})
        count = min(n-batch*c.TRAIN,c.TRAIN)
        x = c.learn(data.key,data.target[:count],data.x[:count],(h*data.quality).sum(1)[:count],reads)
        power = np.square((x*data.target[:count]).sum(1))
        sheet = power[:,None]*data.goal[:count]+data.noise[:count]
        groups.append({k:v[:count] for k,v in data.quiz.items()})
        papers.append(sheet)
        strength.extend(power.tolist())
    fields = {k:np.concatenate([part.pop(k) for part in groups]) for k in c.CODES}
    return fields,np.concatenate(papers),float(np.mean(strength))


def amplitudes(y, p):
    return np.maximum(0,(p*y).sum(1,keepdims=True))/(p*p).sum(1,keepdims=True)


def fit_joint(fields, y, initial, steps=24):
    codes = sorted(initial)
    x = np.concatenate([fields[k] for k in codes],axis=2).reshape(y.size,-1)
    sizes = [len(initial[k]) for k in codes]
    penalty = SIGMA2*np.repeat(sizes,sizes)
    w = np.concatenate([initial[k] for k in codes]).astype(np.float32)
    def evaluate(coef):
        p = 1+(x@coef).reshape(y.shape)
        a = amplitudes(y,p)
        residual = a*p-y
        return float((residual**2).sum()+(penalty*coef**2).sum()),residual,a

    value, residual, a = evaluate(w)
    losses = [value]
    for _ in range(steps):
        grad = x.T@((residual*a).ravel().astype(np.float32))+penalty*w
        move = grad/(y.shape[1]*(a*a).sum()+penalty)
        for j in range(12):
            proposal = (w-2.**(-j)*move).astype(np.float32)
            change,r,b = evaluate(proposal)
            if change<value:
                value,residual,a,w = change,r,b,proposal
                losses.append(value)
                break
        else:
            break
    return dict(zip(codes,np.split(w,np.cumsum(sizes)[:-1]),strict=True)),losses


def estimate(fields, y, known):
    strength = np.sqrt(np.maximum(0, (y*y).sum(1,keepdims=True)-y.shape[1]*SIGMA2))
    unweighted = c.signal(fields,y)
    weighted = c.signal(fields,y*strength)
    options = {"moment":fit.pooled_controls(unweighted,known)["pool"]}
    losses = {}
    for name,keys in (("estimated",fit.pooled_controls(weighted, known)["pool"]),
                      ("given",known)):
        code = {k:weighted.block(k) for k in keys}
        options[name],losses[name] = fit_joint(fields,y,code)
    return options,losses


def evaluation(book, law):
    """New task key. Share the actual client draws across all comparisons."""
    rows = []
    for i in range(0,reset.N,reset.BATCH):
        key = (KEY,i)
        rotation,corr,overlap = reset.load_batch(key,reset.BATCH,book,law)
        rows.append((corr,overlap,*reset.clients(key,rotation,(*book,"extra"))))
    out = {}
    for name in book:
        hits,alt,costs = [np.concatenate([row[j][name] for row in rows],axis=1)
                          for j in (2,3,4)]
        out[name] = dict(**reset.clinic.summarize(reset.WIDTHS,hits), valid=hits.tolist(),
                         alternatives=int(alt.sum()),used=costs.sum(1).tolist(),
                         correlation=float(np.mean([row[0][name] for row in rows])),
                         overlap=float(np.mean([row[1][name] for row in rows])))
    return out


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    raw = fit.OUT.read_bytes()
    record = json.loads(raw)
    programs = reset.register(record)
    reference = record["truth"]
    book = {reference:programs[reference], c.tag({}):{}}
    models = {}
    for mode,items in record["modes"].items():
        for name in ("live","greedy"):
            k = items["history"][-1][name]["program"]
            models[mode+"_"+name] = k
            book[k] = programs[k]
    rows = []
    for reads in LENGTHS:
        full = BUDGET*(c.READS+1)//(reads+1)
        limited = BUDGET*c.READS//reads
        fields,papers,mean = gather(reads, full, book[reference])
        for n in sorted({full,limited}):
            options,losses = estimate({k:v[:n] for k,v in fields.items()},papers[:n],book[reference])
            tags = {name:c.tag(p) for name,p in options.items()}
            book.update({tags[name]:p for name,p in options.items()})
            row = dict(steps=reads, worlds=n,visits=n*(1+reads),numbers=n*(c.D*reads+c.SOURCES),
                       tags=tags, bands={k:"".join(sorted(p)) for k,p in options.items()},
                       full_mean_overlap=mean, objectives=losses)
            print(reads,n,row["bands"],mean,round(perf_counter()-start,2),flush=True)
            rows.append(row)
        del fields
    results = evaluation(book,reference)
    for row in rows:
        print(row["steps"],row["worlds"],{k:results[t]["pooled"][0] for k,t in row["tags"].items()})
    result = dict(key=KEY, law=reference, models=models, rows=rows, results=results,
                  lock=sha256(raw).hexdigest(), code=sha256((HERE/"contrast_static.py").read_bytes()).hexdigest(),
                  seconds=perf_counter()-start)
    with OUT.open("x") as dst:
        print(json.dumps(result,separators=(",",":"),allow_nan=False),file=dst)


if __name__=="__main__":
    main()
