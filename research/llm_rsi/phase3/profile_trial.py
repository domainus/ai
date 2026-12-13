"""19B. Score a state update and a fresh student built from its intermediate states."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from . import crew, dialects, profile_batch as pb, profile_rule as pr, profile_school as school
from .domain import HERE, seed
from .market_trial import save
from .offspring import start
from .pilot import digest, measure

RUNGS=(12,15,18,21,24,27,30)
COUNT=16
ATTEMPTS=16


def pack(pool,key,traces):
    direct,history,rules=school.train(pool,key,traces)
    actors={r.key():r for h in direct.values() for r in h}
    kids,reset=school.reset(pool,key,actors,traces[-1])
    labels={}
    for m in school.MODES:
        for a in school.ARMS:
            seq=direct[m+"/"+a]
            for g,r in enumerate(seq):
                if a!="self" and g!=6:
                    continue
                label=m+"/"+(f"G{g}" if a=="self" else a)
                labels["direct/"+label]=r.key()
                child=kids[m][r.key()]
                rules[child.key()]=child
                labels["rebuild/"+label]=child.key()
    for a in ("local","row","bridge","blend"):
        x=pr.baseline(a)
        labels[a]=x.key()
        rules[x.key()]=x
    for tag in ("direct","rebuild"):
        for m in school.MODES:
            code=f"{tag}/{m}/"
            labels[code+"extra"]=labels[code+"G0"]+"+"
    record=dict(labels=labels,registry={k:r.describe() for k,r in rules.items()},
                history=history,reset=reset)
    return record,{k.rstrip("+"):rules[k.rstrip("+")] for k in labels.values()}


def grade(task):
    key,i,rules,extra=task
    k=seed(key,"transfer",i)
    u=dialects.rotation(seed(k,"transform"),school.D)
    practice,_=pb.one_school(seed(k,"practice"),u,18,4,16,school.N)
    test=[pb.one_school(seed(k,"fresh",m),u,28,5,m,1)[0] for m in RUNGS]
    rows={}
    for name,rule in rules.items():
        field,_=pr.trajectory(practice,rule)
        mat=pr.bridge(practice,field)
        fields=[pr.trajectory(x,rule,mat)[0] for x in test]
        for factor in ((2,4) if name in extra else (2,)):
            work=[x.solve(h,ATTEMPTS,factor)[1].sum((0,1)).tolist()
                  for x,h in zip(test,fields,strict=True)]
            rows[name+("+" if factor==4 else "")]=dict(
                alignment=float((mat*u).sum()/school.D),work=work)
    return dict(source=sum(p.cost for x in [practice,*test] for p in x.pairs).tolist(),scores=rows)


def aggregate(rows):
    out={}
    for k in rows[0]["scores"]:
        results=[x["scores"][k] for x in rows]
        work=np.array([r["work"] for r in results])
        out[k]=dict(work=work.sum((0,1)).tolist(),
                    alignment=float(np.mean([r["alignment"] for r in results])),
                    passes=measure(work[:,:,0].tolist(),RUNGS))
    return out


def gate(summary,labels,prefix):
    data={s.removeprefix(prefix):summary[v]["passes"] for s,v in labels.items()
          if s.startswith(prefix)}
    steps=[data[f"G{g}"] for g in range(7)]
    refs={k:v for k,v in data.items() if not k.startswith("G") or k=="G0"}
    if prefix.startswith("direct/"):
        refs.update({k:summary[v]["passes"] for k,v in labels.items() if "/" not in k})
    out={}
    for metric in ("1","4","16"):
        z=[x[metric]["mean"] for x in steps]
        margin=z[-1]-max(r[metric]["mean"] for r in refs.values())
        out[metric]=dict(gains=sum(x<y for x,y in zip(z,z[1:])),
                         margin=margin,pass_margin=margin>=(0 if metric=="16" else .02))
    out["rung"]=steps[-1]["1"]["d"]>max(v["1"]["d"] for v in refs.values())
    out["passed"]=out["rung"] and all(out[k]["pass_margin"] for k in ("1","4","16")) and all(
        out[k]["gains"]>=3 for k in ("1","4"))
    return out


def main(key=school.KEY):
    lock=HERE/f"profiles-{key}.json"
    dest=HERE/f"profile-counts-{key}.json"
    if lock.exists() or dest.exists():
        raise FileExistsError("spent")
    t=perf_counter()
    crew.kernel()
    provenance=start(["PROFILE_TRIAL.md"])
    writer=school.Writer()
    traces=[writer.propose(key,g) for g in range(1,8)]
    print("Qwen",round(perf_counter()-t,2))
    with ThreadPoolExecutor(6) as pool:
        record,rules=pack(pool,key,traces)
        record.update(seed=key,provenance=provenance,draws=traces,setup=writer.setup,
                      seconds=perf_counter()-t)
        save(lock,record)
        print("locked",digest(record),len(rules),round(perf_counter()-t,2))
        labels=record["labels"]
        extra={k[:-1] for k in labels.values() if k.endswith("+")}
        rows=list(pool.map(grade,[(key,i,rules,extra) for i in range(COUNT)]))
    summary=aggregate(rows)
    gates={p+"/"+m:gate(summary,labels,p+"/"+m+"/")
           for p in ("direct","rebuild") for m in school.MODES}
    save(dest,dict(lock=digest(record),summary=summary,rows=rows,gates=gates,
                   seconds=perf_counter()-t))
    for label,k in labels.items():
        v=summary[k]
        print(label,v["work"][0],[round(z["mean"],4) for z in v["passes"].values()],
              v["passes"]["1"]["d"])
    print("passed", {k:v["passed"] for k,v in gates.items()}, perf_counter()-t)


if __name__=="__main__":
    main()
