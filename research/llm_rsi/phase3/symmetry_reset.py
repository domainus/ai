"""Score the committed procedures after erasing every local source estimate and solver."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import belief, clinic, curator as c, curator_reset as cr
from . import symmetry as s, symmetry_fit as fit
from .domain import HERE, seed

KEY, POPULATIONS = 8823, 48
OUT = HERE/f"symmetry-reset-{KEY}.json"


def tag(program):
    return sha256(json.dumps(program, separators=(",",":")).encode()).hexdigest()


def registry(data):
    wanted = [(), data["hidden"]]
    for mode, controls in data["controls"].items():
        wanted.extend(controls.values())
        for row in data["history"]:
            wanted.extend(v["program"] for v in row["modes"][mode].values())
    for program in wanted:
        s.span(program)
    return {tag(x):x for x in wanted}


def train(school, book):
    weights, info = {}, {}
    for name, program in book.items():
        all_data, _, receipt = school.complete(program)
        w = s.train(program,all_data)
        weights[name] = w
        info[name] = dict(**receipt, solver=c.digest(w), corr=float(w@school.law/s.P))
    weights["untrained"], weights["oracle"] = c.START, school.law
    return weights, info


def client(key, weights, truth):
    """A fresh task after fitting the source population. Same prompts and starts."""
    rng = np.random.default_rng(seed("symmetry-transfer",key))
    reports = c.stream(("symmetry-client",key),1,384,64)
    goal = c.unit(reports.combine(truth))[0]
    states = {name:c.unit(reports.combine(w))[0] for name,w in weights.items()}
    states["long"] = states[tag(())]
    result = {k:dict(valid=[],used=0,alt=0) for k in states}
    result["graph"] = dict(valid=[],used=0,alt=0)
    for m in cr.WIDTHS:
        x = rng.standard_normal((1,cr.SITES,m,64),dtype=np.float32)
        wanted = (x@goal).argmax(2)
        graph = c.network.draw(rng,wanted,m,.91*m**(-2/(cr.SITES-1)))
        noise = .15*rng.standard_normal((1,cr.REPEATS,cr.SITES,m),dtype=np.float32)
        for name, cell in result.items():
            u = states[name if name!="graph" else tag(())]
            score = x@u
            if name=="graph":
                score = belief.beliefs(graph,score)
            path, used = belief.search(graph,score[:,None]+noise,gap=name=="graph",
                                       cap=c.CAP*(2 if name=="long" else 1))
            legal = path[:,:,0]>=0
            cell["valid"].append(int(legal.sum()))
            cell["used"] += int(used.sum())
            cell["alt"] += int((legal & (path!=wanted[:,None]).any(2)).sum())
    return result


def merge(rows):
    result = {}
    for name in rows[0]:
        hits = np.array([r[name]["valid"] for r in rows]).T
        result[name] = dict(**clinic.summarize(cr.WIDTHS,hits), valid=hits.tolist(),
                            used=sum(r[name]["used"] for r in rows),
                            alt=sum(r[name]["alt"] for r in rows))
    return result


def gate(mode, data, results):
    history = [r["modes"][mode] for r in data["history"]]
    path = [tag(())]+[tag(r["live"]["program"]) for r in history]
    forks = {g:[tag(row[a]["program"]) for a in fit.FORKS]
             for g,row in enumerate(history,1) if g>=3}
    rivals = [tag(()),"long","untrained","graph"]
    rivals.extend(tag(history[-1][k]["program"]) for k in fit.ARMS[1:])
    rivals.extend(tag(x) for k,x in data["controls"][mode].items() if not k.startswith("live_"))
    return cr.measure(results,path,rivals,forks)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    clock = perf_counter()
    raw = fit.OUT.read_bytes()
    data = json.loads(raw)
    for name,digest in data["sources"].items():
        if sha256((HERE/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("changed source: "+name)
    book = registry(data)
    print(len(book),"programs",flush=True)
    rows, reports = [], []
    for i in range(POPULATIONS):
        key = (KEY,i)
        school = s.school(key,data["hidden"],fit.N)
        weights, receipts = train(school,book)
        rows.append(client(key,weights,school.law))
        reports.append(dict(first=school.initial, fits=receipts))
        if (i+1)%8==0:
            print("populations",i+1,round(perf_counter()-clock,2),flush=True)
    cells = merge(rows)
    screens = {name:gate(name,data,cells) for name in data["controls"]}
    result = dict(key=KEY, fit=sha256(raw).hexdigest(), programs=book,
                  clients=cells, reports=reports, screens=screens, seconds=perf_counter()-clock)
    print(screens)
    with OUT.open("x") as f:
        print(json.dumps(result, allow_nan=False, separators=(",",":")),file=f)


if __name__ == "__main__":
    main()
