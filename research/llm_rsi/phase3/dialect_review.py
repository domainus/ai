"""Post hoc control on retired public 7501. No search to infer the map."""
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np

from . import crew, dialect_law as law, dialects, dialect_screen as s, profile_bp as bp
from .domain import HERE, seed
from .market_trial import save
from .pilot import digest, measure

FIELDS = {"flat":lambda t:np.zeros(len(t.x)), "norm":law.norm_field, "row":bp.log_ratio}


def collect(i):
    u = s.transform(i)
    total = {a:np.zeros_like(u) for a in FIELDS}
    edges=0
    for j in range(36):
        t=seed(s.KEY,i,"practice",*divmod(j,6))
        q=2*dialects.direction(seed(t,"market"),s.D)
        old,_=dialects.example(seed(t,"a"),q,12,4,6)
        new,_=dialects.example(seed(t,"b"),u@q,12,4,10)
        edges+=int(old.x.sum()+new.x.sum())
        for k, f in FIELDS.items():
            a, c = [bp.soft(table,f(table)) for table in (old,new)]
            total[k] += np.outer(c,a)/(s.D/4+old.rho+new.rho)
    return {k:law.partial(v) for k,v in total.items()},edges


def test(row):
    i,m,models=row
    e,_=law.draw(seed(s.KEY,i,"end",m),s.transform(i),(28,5,m))
    return {k:e.new.solve(e.key,v@e.vector(),16)[1].sum(0).tolist() for k,v in models.items()}


def study(pool):
    t=perf_counter()
    trials=json.loads((HERE/"dialects-counts-7501.json").read_bytes())
    schools=list(pool.map(collect,range(s.SIZE)))
    models,edges=zip(*schools,strict=True)
    lock=digest([{k:v.tolist() for k,v in school.items()} for school in models])
    t1=perf_counter()
    print("Static fits",lock,t1-t)
    out=list(pool.map(test,[(i,m,sheet) for i,sheet in enumerate(models) for m in s.RUNGS]))
    results={}
    for name in FIELDS:
        work=np.asarray([v[name] for v in out])
        alignment=[float((r[name]*s.transform(i)).sum()/s.D) for i,r in enumerate(models)]
        results[name]=dict(align=alignment,work=work.sum(0).tolist(),passes=measure(work[:,0].tolist(),s.RUNGS))
    return dict(original=digest(trials),lock=lock,edges=sum(edges),sweeps=12,rows=out,
                summary=results,fit_seconds=t1-t,total_seconds=perf_counter()-t)


if __name__=="__main__":
    dest=HERE/"dialects-bp-7501.json"
    if dest.exists():
        raise FileExistsError(dest)
    crew.kernel()
    with ThreadPoolExecutor(4) as pool:
        data=study(pool)
    save(dest,data)
    for name, r in data["summary"].items():
        print(name,round(np.mean(r["align"]),4),r["work"],
              [v["mean"] for v in r["passes"].values()],r["passes"]["1"]["d"])
    print(data["total_seconds"])
