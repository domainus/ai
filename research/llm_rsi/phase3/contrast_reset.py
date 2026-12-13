"""Public client reset with equalized observation and extra search controls."""
from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import clinic, network, contrast as c, contrast_fit as fit
from .domain import HERE, seed

KEY, N, BATCH = 8702, 192, 8
SITES, REPEATS, CAP = 20, 16, 64
WIDTHS = (12,16,20,24,32,48,64)
EXTRA = (fit.STEPS*2*c.TRAIN*(c.READS+1))//N
OUT = HERE/f"contrast-{KEY}.json"


def register(record):
    programs = {}
    for digest, rows in record["programs"].items():
        p = {k:np.asarray(v) for k,v in rows.items()}
        if c.tag(p)!=digest:
            raise ValueError("program changed")
        programs[digest] = p
    if record["truth"]!=c.tag(c.law(fit.KEY)) or c.tag({}) not in programs:
        raise ValueError("missing law or baseline")
    return programs


def load_batch(key, n, programs, law):
    panel = c.panels(key, n, 15)
    target, initial = c.directions(key, n)
    goal = c.field(panel, programs[law])
    states, corr, overlaps = [], {}, {}
    for name, program in [*programs.items(), ("extra",{})]:
        h = c.field(panel, program)
        gain = (h*goal).sum(1)
        count = c.CLIENT+(EXTRA if name=="extra" else 0)
        x = c.learn(key, target, initial, gain, count)
        states.append(x)
        corr[name] = gain.tolist()
        overlaps[name] = np.square((x*target).sum(1)).tolist()
    # Q^T[v,x1,...,xm]. Orthogonal features outside this span cancel.
    rotation = np.linalg.qr(np.stack([target,*states], axis=2),mode="r")
    return rotation, corr, overlaps


def clients(key, rotation, names):
    rng = np.random.default_rng(seed("contrast-clients", key))
    n = len(rotation)
    hits, alt, costs = {}, {}, {}
    for k in (*names,"long"):
        hits[k], alt[k], costs[k] = [], [], []
    for m in WIDTHS:
        field = rng.normal(size=(n,SITES*m,rotation.shape[1]))
        projected = abs(field@rotation).reshape(n,SITES,m,-1)
        wanted = projected[:,:,:,0].argmax(2)
        graph = network.draw(rng, wanted, m, .91*m**(-2/(SITES-1)))
        noise = .15*rng.standard_normal((n,REPEATS,SITES,m),dtype=np.float32)
        priority = np.zeros((n,REPEATS,SITES),np.int32)
        for i,name in enumerate(names,1):
            scores = projected[:,None,:,:,i]+noise
            order = np.argsort(-scores,axis=-1,kind="stable")
            for label in ((name,"long") if name==c.tag({}) else (name,)):
                path,steps = network.solve(graph,order,priority,CAP*(1+(label=="long")))
                good = path[:,:,0]>=0
                diff = good & (path!=wanted[:,None,:]).any(2)
                hits[label].append(good.sum(1))
                alt[label].append(diff.sum(1))
                costs[label].append(steps.sum(1))
    return hits, alt, costs


def deploy(programs, law, n=N):
    if n%BATCH:
        raise ValueError("whole public batches only")
    rows = []
    for i in range(0,n,BATCH):
        key = (KEY,i)
        rotation, corr, overlap = load_batch(key,BATCH,programs,law)
        rows.append((corr,overlap,*clients(key,rotation,(*programs,"extra"))))
        if (i+BATCH)%32==0:
            print("worlds",i+BATCH,flush=True)
    results = {}
    for name in (*programs,"extra","long"):
        ref = c.tag({}) if name=="long" else name
        hits, alt, costs = (np.concatenate([row[i][name] for row in rows],axis=1)
                            for i in (2,3,4))
        results[name] = dict(**clinic.summarize(WIDTHS,hits,REPEATS),valid=hits.tolist(),
                             alternatives=int(alt.sum()), used=costs.sum(1).tolist(),
                             correlation=float(np.mean([row[0][ref] for row in rows])),
                             overlap=float(np.mean([row[1][ref] for row in rows])))
    return results


def successes(cell):
    return np.array([sum(comb(REPEATS,k)-comb(REPEATS-h,k)
                         for row in cell["valid"] for h in row)
                     for k in (1,4,16)],dtype=np.int64)


def screen(mode, results):
    counts = {k: successes(v) for k,v in results.items()}
    base = c.tag({})
    line = [base]+[r["live"]["program"] for r in mode["history"]]
    growth, productive = [], []
    for g, (old,new) in enumerate(zip(line,line[1:]),1):
        if (counts[new][:2]>counts[old][:2]).all():
            growth.append(g)
            if g>=3 and all((counts[new][:2]>counts[mode["history"][g-1][arm]["program"]][:2]).all()
                            for arm in fit.FORKS):
                productive.append(g)
    end = mode["history"][-1]
    controls = dict(**mode["controls"],initial=base,extra="extra",long="long",
                    fixed=end["fixed"]["program"],first=end["first"]["program"])
    rivals = list(controls.values())
    best = np.max([counts[k] for k in rivals],axis=0)
    delta = counts[line[-1]]-best
    denom = np.array([results[base]["total"]//REPEATS*comb(REPEATS,k) for k in (1,4,16)])
    depth = results[line[-1]]["depth"][0]
    width = max(results[k]["depth"][0] for k in rivals)
    won = (len(growth)>=3 and len(productive)>=2 and (50*delta[:2]>=denom[:2]).all()
           and delta[2]>=0 and depth>width)
    gap = counts[line[-1]]-counts[end["greedy"]["program"]]
    return dict(growth=growth, productive=productive, controls=controls, depth=depth,
                competitor=width, gains=(delta/denom).tolist(), model_minus_greedy=(gap/denom).tolist(),
                passed=bool(won))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    clock = perf_counter()
    raw = fit.OUT.read_bytes()
    record = json.loads(raw)
    programs = register(record)
    results = deploy(programs,record["truth"])
    checks = {name:screen(mode,results) for name,mode in record["modes"].items()}
    print(checks)
    data = dict(key=KEY, source=sha256((HERE/"contrast_reset.py").read_bytes()).hexdigest(),
                locked=sha256(raw).hexdigest(), worlds=N, results=results, checks=checks,
                seconds=perf_counter()-clock)
    with OUT.open("x") as dst:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=dst)


if __name__=="__main__":
    main()
