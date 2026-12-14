"""Public, single-pass ceiling check. Materialize counterfactuals on a common tape."""

from collections import Counter
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import factor_bp as bp, factors as f, factor_intervene as u, factor_repair as rp
from . import factor_panel as panel, factor_repair_model as pm
from .domain import HERE

TRAIN, TEST = 9257, 9258
SIZES = (16,20,24,28)
JOBS = 12


def cost(work):
    _,scored,messages,rows=work
    return int(scored+4*messages+rows)


def census(t,k):
    """One common random tape per index. No score is a function of these outcomes."""
    sizes=[]
    prices=[]
    for j in range(len(t.free)):
        a=u.change(t,k,j)
        prices.append(cost(a.work))
        sizes.append(len(a.word))
    return np.array(sizes),np.array(prices)


def schools():
    start=perf_counter()
    total=Counter()
    books=[]
    for n in (12,14,16):
        for i in range(128):
            k=[TRAIN,n,i]
            t,h,w,batch=u.make(f.sample(n,2.4,k),k)
            a,c=census(t,k)
            x=u.signals(t)
            win=a<len(t.word)
            hit=np.arange(len(a))==h
            total.update(cases=1,labels=int(h>=0),verified=int((win&hit).sum()),
                         any=int(win.any()),trials=len(a),wins=int(win.sum()),
                         initial=cost(t.base.work),suffixes=cost(w),veto=int(c.sum()),
                         siblings_messages=int(batch.info[:,2].sum()))
            books.append((x,dict(locate=hit,verify=hit&win,all=win,discount=win/(c/cost(t.base.work)+.025))))
    return books,dict(total,seconds=perf_counter()-start)


def score(x,tables):
    n=len(x)
    price=np.log(x[:,0]/x[:,0].max()+.015)
    out=dict(late=x[:,10],ratio=-x[:,12],belief=-x[:,3],alternate=-x[:,14],
             cheap_ratio=-x[:,12]-price,cheap_belief=-x[:,3]-price)
    codes=pm.encode(x)
    for name,y in tables.items():
        z=y[codes]/max(y.std(),1e-6)
        out[name]=z
        out["cheap_"+name]=z-1.75*price
    for z in out.values():
        if z.shape!=(n,) or not np.isfinite(z).all():
            raise ArithmeticError("invalid priority")
    return out


def prefix(lengths,prices,idx,base,budget):
    # The first overflow stops the stream. Charge all remaining budget,
    # suppress the answer and never skip to later cheap trials.
    used=np.cumsum(prices[idx])
    count=int(np.searchsorted(used,budget,side="right"))
    value=int(lengths[idx[:count]].min(initial=base))
    billed=budget if count<len(idx) else int(used[-1])
    return value,count,billed


def measure(t,k,tables):
    x=u.signals(t)
    if not len(x):
        raise ValueError("expected at least one free move")
    priority=score(x,tables)
    a,c=census(t,k)
    base=len(t.word)
    budget=cost(t.base.work)
    stats={}
    for name,z in priority.items():
        idx=np.argsort(-z,kind="stable")
        one=idx[0]
        value,n,billed=prefix(a,c,idx,base,budget)
        stats[name]=(int(a[one]<base),float(c[one]/budget),value,n,billed)
    other=rp.Trace(t.job,[k,"restart"])
    if not other.check(other.word):
        raise ArithmeticError("restart")
    paid=cost(other.base.work)
    fix=int(len(other.word)<base)
    stats["restart"]=(fix,paid/budget,min(len(other.word),base) if paid<=budget else base,
                      int(paid<=budget),min(paid,budget))
    stats["oracle"]=(int(a.min()<base),0,int(min(base,a.min())),len(a),int(c.sum()))
    stats["original"]=(0,0,base,0,0)
    return stats,np.array([base,budget,len(a),int(c.sum()),paid,len(other.word)])


def witness(job,k):
    sizes=[]
    for ticks,gain in ((1,5.),(3,5.),(3,12.),(1,1.5)):
        b=bp.run(job,bp.Policy(ticks=ticks,gain=gain),8,[k,"ref",ticks,gain])
        b.replay(job)
        sizes.extend(b.sizes)
    return int(min(sizes))


def reduce(stats,base,refs):
    shape=base.shape
    result={}
    for name,v in stats.items():
        one,price,a,count,bill=np.array(v).reshape(*shape,5).transpose(3,0,1,2)
        hits={n:(r<=ref).sum(1).tolist() for n,r,ref in zip(SIZES,a,refs,strict=True)}
        wins=(a<base)
        result[name]=dict(**panel.rates(hits),hits=hits,one=float(one.mean()),price=float(price.mean()),
                          short=float(wins.mean()),trials=float(count.mean()),paid=int(bill.sum()),
                          saved=int((base-a).sum()),per_job=wins.sum(-1).tolist(),
                          length=int(a.sum()),digest=sha256(a.astype("<i4").tobytes()).hexdigest())
    return result


def evaluate(tables):
    rows={}
    ref=[]
    totals=[]
    start=perf_counter()
    for job,k in panel.panel(TEST,JOBS,SIZES,2.4):
        ref.append(witness(job,k))
        for j in range(panel.ATTEMPTS):
            key=[k,"attempt",j]
            t=rp.Trace(job,key)
            if not t.check(t.word):
                raise ArithmeticError("initial")
            rec,line=measure(t,key,tables)
            totals.append(line)
            for name,row in rec.items():
                rows.setdefault(name,[]).append(row)
        if k[-1]==JOBS-1:
            print("public",job.n,round(perf_counter()-start,1),flush=True)
    shape=len(SIZES),JOBS,panel.ATTEMPTS
    totals=np.array(totals).reshape(*shape,6)
    base=totals[...,0]
    refs=np.array(ref).reshape(*shape[:2],1)
    report=reduce(rows,base,refs)
    # All physically executed compiles, including failed and censored trials.
    checked=len(ref)*32+2*base.size+int(totals[...,2].sum())
    return dict(results=report,physical=totals.sum((0,1,2)).tolist(),replayed=checked,
                refs=ref,seconds=perf_counter()-start)


def train():
    import torch
    from . import factor_repair_learn as l
    torch.set_num_threads(1)
    data,budget=schools()
    model=l.head()
    start=perf_counter()
    tables=dict(g0=model.base.numpy())
    for arm in ("locate","verify","all","discount","direct"):
        direct=arm=="direct"
        y="verify" if direct else arm
        tables[arm]=l.train(model,[(x,v[y]) for x,v in data],TRAIN,
                            direct=direct,lr=.08 if direct else .0006)
    return tables,dict(**model.meta,school=budget,fit_seconds=perf_counter()-start)


def judge(r):
    one=max(r[n]["one"] for n in ("ratio","belief","alternate","g0","direct","restart"))
    cheap=max(r[n]["short"] for n in ("late","cheap_ratio","cheap_belief","cheap_g0",
                                        "cheap_direct","restart"))
    return dict(one=r["verify"]["one"]>=one+.02,
                budget=r["cheap_verify"]["short"]>=cheap+.015,
                deploy=r["cheap_verify"]["mean"][0]>=r["late"]["mean"][0]+.01,
                forecast=r["cheap_verify"]["short"]>=r["cheap_all"]["short"])


def run():
    if not __debug__:
        raise RuntimeError("replay checks required")
    rp.engine()
    bp.native()
    tables,training=train()
    print(training,flush=True)
    report=evaluate(tables)
    gates=judge(report["results"])
    src=["factor_"+f+".py" for f in ("bp","intervene","repair","repair_learn","repair_trial",
                                      "repair_model","lora","model","panel","search")]
    src+=["factor_bp.cpp","factor_repair.cpp","factor.cpp","factors.py","domain.py","proposer.py"]
    d=dict(**report,train=training,policies={k:a.tolist() for k,a in tables.items()},
           gates=gates,sources={s:sha256((HERE/s).read_bytes()).hexdigest() for s in src})
    with (HERE/f"factor-repair-{TEST}.json").open("x") as out:
        print(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False),file=out)
    print(gates)


if __name__=="__main__":
    run()
