"""Public 46E. Assess diagnostic accuracy without teaching on audit answers."""

from collections import Counter
from functools import lru_cache
import json
from time import perf_counter

import numpy as np

from . import factors as f, factor_exact as x, factor_bp as bp, factor_search as s
from . import factor_lesson as l
from .domain import HERE, seed


class Audit:
    def __init__(self,field):
        self.field=field
        self.nodes=0
        self.size=lru_cache(None)(self.size)

    def size(self,r):
        if not r:
            return 0
        cost,_,work=x.solve(self.field.instance(r))
        self.nodes+=int(work[0])
        return int(cost[0])

    def truth(self,r,p):
        return self.size(r)-self.size(r&~self.field.masks[p])


def diagnose(grid,key):
    field=grid.field
    rng=np.random.default_rng(seed("square",key))
    a,b=grid.path
    start=len(field.cache)
    cell=grid.locate()
    added=len(field.cache)-start
    edges=grid.face(cell.i,cell.j)
    bits=tuple(field.value(*e) for e in edges)
    accuse=l.blame(bits)
    control=grid.face(int(rng.integers(len(a))),int(rng.integers(len(b))))
    naive=next(i for i,p in enumerate(a) if p not in b)
    costs=[0,0,0]

    def short(r,h):
        return l.restrict(field,r,b)

    def infer(r,h):
        job=field.instance(r)
        batch=bp.run(job,bp.Policy(),1,[key,h])
        batch.replay(job)
        costs[:]=[int(u+v) for u,v in zip(costs,batch.info[0],strict=True)]
        return min(short(r,h),int(batch.sizes[0]))

    # Store all decisions before using the exact checker.
    restricted,c0=l.bisect(grid,short)
    estimate,c1=l.bisect(grid,infer)
    audit=Audit(field)
    def errors(terms):
        return [int(field.value(*t)!=audit.truth(*t)) for t in terms]
    err=errors(edges)
    other=errors(control)
    def bad(h):
        return 1-audit.truth(grid.prefix[0][h],a[h])
    certified,c2=l.bisect(grid,lambda r,h:audit.size(r))
    if not bad(certified) or not any(err):
        raise ArithmeticError("missed a guaranteed error")
    directed=[bits[0],bits[1],1-bits[2],1-bits[3]]
    base=sum(x*y for x,y in zip(directed,err,strict=True))/sum(directed)
    active=[int(bool(field.masks[p]&r)) for r,p in edges]
    possible=np.multiply(directed,active)
    simple=float(np.dot(possible,err)/possible.sum())
    row=[len(a),len(b),audit.size(field.root),cell.queries,added,cell.i,cell.j,
         "".join(map(str,bits)),"".join(map(str,err)),sum(other),err[accuse],base,
         bad(naive),bad(restricted),bad(estimate),bad(certified),c0,c1,c2,*costs,audit.nodes,simple]
    audit.size.cache_clear()
    return row


FIELDS=("greedy", "challenger", "optimum", "reads", "new_states", "i", "j", "bits",
        "errors", "random_errors", "pattern", "positive", "missing", "skip", "infer",
        "exact", "calls_skip", "calls_infer", "calls_exact", "free", "candidates",
        "messages", "nodes", "active")


def summarize(rows):
    count=len(rows)
    total=sum(r[0]-r[2] for r in rows)
    out={name:float(np.mean([r[k] for r in rows])) for k,name in enumerate(FIELDS)
         if name not in ("bits","errors")}
    return dict(out,count=count,all_errors=total,exhaustive=int(sum(r[0]*r[1] for r in rows)),
                cells=dict(Counter(r[7]+" "+r[8] for r in rows)),
                single=sum(r[8].count("1")==1 for r in rows))


def run(key,per):
    data=json.loads((HERE/"factor-credit-9250.json").read_text())
    tables=data["policies"]
    output={}
    for name in ("start","g6","blend_early","bp"):
        w=bp.Policy() if name=="bp" else np.array(tables[name])
        for mode in ("strong","self"):
            when=perf_counter()
            results={}
            for n in (8,9,10):
                for i in range(per):
                    k=[key,n,i]
                    job=f.sample(n,1.2,k)
                    field=l.Decisions(job,w)
                    a=field.greedy()
                    if mode=="strong":
                        cost,words,_=x.solve(job)
                        b=words[0,:cost[0]].tolist()
                    else:
                        batch=(bp.run if name=="bp" else s.run)(job,w,8,[k,"challenge"])
                        batch.replay(job)
                        index=batch.sizes.argmin()
                        b=batch.words[index,:batch.sizes[index]].tolist()
                    if not f.verify(job,f.emit(job,a),len(job.rows)+len(a)):
                        raise ArithmeticError("invalid greedy")
                    if len(b)<len(a):
                        results[f"{n}-{i}"]=diagnose(l.Grid(field,a,b),k)
            stats=summarize(list(results.values()))
            print(mode,name,stats["count"],*[round(stats[q],3) for q in
                ("pattern","active","missing","skip","infer")],flush=True)
            output[mode+"_"+name]=dict(summary=stats,rows=results,seconds=perf_counter()-when)
    return dict(key=key,per=per,fields=FIELDS,arms=output)


if __name__=="__main__":
    result=run(9255,256)
    with (HERE/"factor-square-9255.json").open("x") as h:
        json.dump(result,h,sort_keys=True,separators=(",",":"),allow_nan=False)
        h.write("\n")
