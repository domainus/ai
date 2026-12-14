"""Fresh learners and a public deployment monitor after all source fits have closed."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import unique_train as a, unique_teacher as t

CHECK=9096
RESET=9097
PUBLIC=9098
PER=1024
T=22
COST=a.K*a.SLOTS
CONTROLS=("fixed","first","qwen","search","lm22","g0","g1","extra")


def calibration(book,size=16384):
    panel=t.cases(CHECK,size)
    trials=[panel.rollout(book,w) for w in (book.start,book.source_rule(22))]
    values={}
    info={}
    for mode in ("posterior","union","strong"):
        y,info[mode]=t.compare(panel,trials,mode)
        values[mode]=np.vstack([y,y[1]-y[0]])
    post=values["posterior"]
    same=trials[0].answer==trials[1].answer
    variance=np.where(same,0.,post[0]+post[1]-post[2]**2)
    if variance.min() < -1e-10:
        raise ArithmeticError("negative conditional variance")
    error=values["strong"]-post
    excess=values["union"][2]-post[2]
    return dict(info=info,contrast_means={s:float(v[2].mean()) for s,v in values.items()},
                error=error.mean(1).tolist(),conditional_mse=float(variance.mean()),
                observed_mse=float(np.mean(error[2]**2)),excess_mse=float(np.mean(excess**2)),
                union_mse=float(np.mean((values["strong"][2]-values["union"][2])**2)),
                gate=bool((abs(error.mean(1))<np.array([.018,.018,.036])).all()))


def teach(book,source,mode):
    out={}
    history={}
    for name,w in source.items():
        panel=t.cases(RESET,a.B)
        x,y,info=t.lessons(RESET,panel,book,w,mode)
        options=t.candidates(book,book.start,[(x,y)])
        out[name],pick=t.jury((RESET,"jury"),a.J,book,options,mode)
        history[name]=dict(lesson=info,decision=pick,policy=out[name].tolist())
    if len({r["lesson"]["contrast"] for r in history.values()})!=1:
        raise ArithmeticError("learner saw changed inputs")
    return out,history


def budget(extra,per=PER):
    q,r=divmod(extra,len(t.screen.SIZES)*t.screen.TRIES)
    if r:
        raise ValueError("equal rungs and whole trials required")
    full,tail=divmod(q,per)
    horizon=T+full
    if horizon+bool(tail)>t.u.CAP:
        raise ValueError("kernel cap")
    return [(x,y) for x,y in [(tail,horizon+1),(per-tail,horizon)] if x]


def deploy(book,w,extra=0,per=PER):
    records=[]
    for k in t.screen.SIZES:
        truth=t.u.tasks(PUBLIC,11,k,per).repeat(t.screen.TRIES)
        noise=t.u.tape((PUBLIC,k),len(truth))
        hits=[]
        calls=0
        offset=0
        digests=[]
        for chunks,cost in budget(extra,per):
            sl=slice(offset,offset+chunks*t.screen.TRIES)
            tr=t.u.run(11,truth[sl],noise[sl],cost,w,products=book.terms)
            hits.append(tr.audit(11,truth[sl]).reshape(-1,t.screen.TRIES))
            calls+=int(tr.calls.sum())
            digests.append(t.screen.digest(truth[sl],tr.probes,tr.answer))
            offset=sl.stop
        records.append(dict(**t.screen.rates(np.concatenate(hits)),calls=calls,digests=digests))
    return dict(rows=records,mean=t.screen.mean(records).tolist(),
                d=max([0]+[k for k,r in zip(t.screen.SIZES,records) if r["value"][0]>=.5]),
                gap=1-t.screen.mean(records)[0],extra=extra)


def gate(rows):
    live=np.array([rows[f"g{g}"]["mean"] for g in range(a.K+1)])
    bench=np.max([rows[n]["mean"] for n in CONTROLS],axis=0)
    running=np.maximum.accumulate(live,axis=0)
    records=(live[1:]>running[:-1]+.002).sum(0)
    return dict(records=records.tolist(),gain=(live[-1]-bench).tolist(),
                ladder=rows["g6"]["d"]>=5,late=bool((live[-1]>=running[-1]-.002).all()),
                growth=bool((records>=3).all()),
                win=bool(((live[-1]-bench)>=np.array([.01,.01,0])).all()))


def read(mode):
    raw=a.path(mode).read_bytes()
    data=json.loads(raw)
    if data["hashes"]!=a.hashes() or data["key"]!=a.KEY or data["mode"]!=mode:
        raise ValueError("training provenance")
    src=t.Book.read("source")
    paths=data["paths"]
    source={f"g{i}":np.array(v) for i,v in enumerate(paths["live"])}
    source.update({n:np.array(paths[n][-1]) for n in a.NAMES[1:]},lm22=src.source_rule(22))
    start=perf_counter()
    rec=t.Book.read("recipient")
    learner,history=teach(rec,source,mode)
    print("reset decisions",[r["decision"]["chosen"] for r in history.values()],flush=True)
    archive={}
    results={}
    with ThreadPoolExecutor(4) as pool:
        for role,book,policies in (("direct",src,source),("reset",rec,learner)):
            results[role]={}
            for name,w in dict(policies,extra=policies["g0"]).items():
                amount=COST if name=="extra" else 0
                tag=(w.tobytes(),amount)
                if tag not in archive:
                    archive[tag]=pool.submit(deploy,book,w,amount)
                results[role][name]=archive[tag]
        for role,policies in results.items():
            for name,future in policies.items():
                r=policies[name]=future.result()
                print(role,name,np.round(r["mean"],4),r["d"],flush=True)
    gates={role:gate(rows) for role,rows in results.items()}
    return dict(mode=mode,training=sha256(raw).hexdigest(),keys=[RESET,PUBLIC],history=history,
                results=results,distinct=len(archive),gates=gates,seconds=perf_counter()-start)


def write(name,compute):
    path=a.HERE/f"unique-{name}.json"
    if path.exists():
        raise FileExistsError(path)
    data=compute()
    print(data.get("gates",data))
    with path.open("x") as f:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f)


if __name__=="__main__":
    import sys
    arg,=sys.argv[1:]
    if arg=="check":
        write(f"calibration-{CHECK}",lambda:dict(calibration(t.Book.read("source")),hashes=a.hashes()))
    else:
        write(f"{arg}-reset-{PUBLIC}",lambda:read(arg))
