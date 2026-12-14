"""Public 37C. Test whether one aggregate bit buys a better update."""

from time import perf_counter

import numpy as np
from . import lesson_trial as d, transaction as tx

t=d.t
r=t.rule
KEY=9121
TRANSFER=9122
VENDORS=9123
# The latter four give the learned similarity directly to the pupil.
ARMS=("live","fixed","one","single","pairs","twice","direct","direct0","scaled","metric")
DIRECT=("direct","direct0","scaled","metric","all")
CONTROLS=("g0","fixed","one","single","direct","direct0","scaled","metric","all","reuse","half","identity")


def sources():
    files=("transaction.py","transaction_trial.py","TRANSACTION.md")
    return {**d.code(),**{f:d.enc.digest(d.HERE/f) for f in files}}


def design(basis,data,new,ref,arm):
    if arm not in DIRECT:
        return data
    y,_,z,_,base=data
    if arm!="scaled":
        y,z=basis.x[new],basis.x[ref]
    if arm in ("metric","all"):
        if new.ndim==1:
            base=basis.k[new[:,None],ref]
        else:
            base=basis.k[new[...,None],ref[:,None,:]]
    return y,.5*y,z,.5*z,base


def fit(w,memory):
    w=w.copy()
    for _ in range(4):
        grad=sum(tx.loss(batch,w)[1] for batch in memory)
        w-=.5*grad/np.linalg.norm(grad)
    if not np.isfinite(w).all():
        raise ArithmeticError("invalid update")
    return w


def collect(room,basis,w,eps,arm):
    data,_,labels=room.prepare("common",basis,eps)
    ref,new,y,c=room.names
    data=design(basis,data,new,ref,arm)
    mode={"single":"single","pairs":"pairs","twice":"single"}.get(arm,"both")
    q=tx.queries(data,w,eps,mode,128 if arm=="twice" else 64)
    answers=q.answer(y,c,eps)
    return tx.observe(data,q,answers,eps),dict(**q.record(answers),book=labels)


def train(rooms,basis,eps,arm):
    start=perf_counter()
    path=[t.initial()]
    memory=[]
    log=[]
    for room in rooms:
        i={"fixed":0,"direct0":0,"one":min(len(path)-1,1)}.get(arm,-1)
        batch,trace=collect(room,basis,path[i],eps,arm)
        memory.append(batch)
        path.append(fit(path[-1],memory))
        log.append(dict(**trace,hash=t.digest(path[-1])))
    run=dict(seconds=perf_counter()-start,log=log)
    swaps={}
    if arm=="live":
        for g in t.FORK:
            for name,i in (("zero",0),("one",1),("lag",g-2)):
                if g==3 and name=="lag":
                    continue
                batch,trace=collect(rooms[g-1],basis,path[i],eps,arm)
                k=name+str(g)
                swaps[k]=fit(path[g-1],[*memory[:g-1],batch])
                log[g-1][name]=dict(**trace,hash=t.digest(swaps[k]))
    return path,swaps,run


def complete(rooms,basis,eps):
    """Spend the entire bit budget fitting a direct similarity to four-bit labels."""
    start=perf_counter()
    memory=[]
    log=[]
    w=t.initial()
    for room in rooms:
        ref,x,y,c=room.practice
        answers=t.binary(y,c,eps)
        data=design(basis,(None,)*5,x,ref,"all")
        memory.append((data,t.likelihood(t.BINARY[None],answers,eps)))
        w=t.improve(w,memory)
        log.append(dict(book=(answers@(1<<np.arange(4))).tolist(),hash=t.digest(w)))
    return w,dict(log=log,seconds=perf_counter()-start)


def freeze(basis,eps):
    rooms=[t.classroom(KEY,g) for g in range(t.GEN)]
    methods={}
    logs={}
    for arm in ARMS:
        path,swaps,logs[arm]=train(rooms,basis,eps,arm)
        if arm=="live":
            methods.update({f"g{i}":w for i,w in enumerate(path)})
            methods.update(swaps)
        elif arm=="direct":
            methods.update({f"m{i}":w for i,w in enumerate(path[:-1])})
            methods[arm]=path[-1]
        else:
            methods[arm]=path[-1]
    methods["all"],logs["all"]=complete(rooms,basis,eps)
    path,_,logs["reuse"]=t.train(rooms,basis,eps,"reuse")
    methods["reuse"]=path[-1]
    for k,a in (("half",.5),("identity",1.)):
        methods[k]=np.eye(t.D,dtype=np.float32)*a
    for name in ("fixed","one"):
        assert logs[name]["log"][0]["hash"]==logs["live"]["log"][0]["hash"]
    assert logs["one"]["log"][1]["hash"]==logs["live"]["log"][1]["hash"]
    return methods,logs


def evaluate(basis,booklist,w,customers,arm):
    if arm not in DIRECT:
        return d.score(basis,[r.write(basis,b,w) for b in booklist],customers)
    arrays=[]
    for ref,new,y,_ in customers:
        scores=[]
        for book,j in zip(booklist,np.array_split(np.arange(len(y)),len(booklist)),strict=True):
            data=r.design(basis,book,new[j],ref[j])
            scores.append(r.predict(design(basis,data,new[j],ref[j],arm),w))
        arrays.append(np.concatenate(scores))
    return arrays


def verdict(rows):
    path=[rows[f"g{i}"] for i in range(t.GEN+1)]
    gains=np.diff([x["hit"][0] for x in path])
    first,last=path[0],path[-1]
    others=[rows[k] for k in CONTROLS]
    delta=[]
    for g in t.FORK:
        swaps=("zero","one","lag") if g>3 else ("zero","one")
        delta.append(path[g]["hit"][0]-max(rows[k+str(g)]["hit"][0] for k in swaps))
    return dict(growth=bool((gains>=.002).sum()>=4 and gains.min()>=-.005 and gains[-2:].sum()>=.005),
                coverage=all(last["hit"][i]>=first["hit"][i]+.02 for i in range(3)),
                rung=last["d"]>first["d"],
                margin=all(last["hit"][i]>=max(x["hit"][i] for x in others)+a
                           for i,a in enumerate((.01,.01,0.))),
                map=last["map"]>=max(x["map"] for x in others),
                causal=sum(v>=.005 for v in delta)>=2 and min(delta)>=-.005,
                clean=last["invalid"]<=.05)


def prediction(log,rows):
    pairs=sum(r["pairs"] for r in log)/(t.GEN*t.BITS)
    ratio=sum(r["price"] for r in log)/sum(r["baseline"] for r in log)
    top=lambda k:rows[k]["hit"][0]
    return dict(few=pairs<.10,small=1.-1.e-12<=ratio<=1.02,
                single=abs(top("g6")-top("single"))<=.025,
                twice=top("twice")>top("g6"),direct=top("direct")>top("g6")+.04)


def experiment(basis,mode):
    start=perf_counter()
    eps=t.MODES[mode]
    programs,logs=freeze(basis,eps)
    hashes={k:t.digest(w) for k,w in programs.items()}
    frozen=perf_counter()
    panels=[t.h.public((TRANSFER,i),[5,6],t.EXAMPLES) for i in range(d.BOOKS)]
    books,trace,_=zip(*(t.school(panel,t.EXAMPLES,eps) for panel in panels),strict=True)
    customers=list(d.mon.benchmark(VENDORS))
    base=evaluate(basis,books,programs["g0"],customers,"g0")
    scale=list(map(d.norm,base))
    rows={}
    adjusted={}
    for k,w in programs.items():
        method="direct" if k.startswith("m") and k[1:].isdigit() else k
        arrays=base if k=="g0" else evaluate(basis,books,w,customers,method)
        rows[k]=d.evaluate(arrays,customers)
        adjusted[k]=d.evaluate(arrays,customers,scale)
    assert hashes=={k:t.digest(w) for k,w in programs.items()}
    forecasts=prediction(logs["live"]["log"],adjusted)
    gates=dict(raw=verdict(rows),adjusted=verdict(adjusted))
    print(mode,forecasts,gates)
    return dict(mode=mode,keys=[KEY,TRANSFER,VENDORS],sources=sources(),fit=logs,
                hashes=hashes,trace=[row.tolist() for row in trace],rows=rows,adjusted=adjusted,
                forecasts=forecasts,gates=gates,seconds=dict(fit=frozen-start,total=perf_counter()-start))


if __name__=="__main__":
    basis=r.load()
    for mode in t.MODES:
        data=experiment(basis,mode)
        d.write(d.HERE/f"transaction-{mode}-{KEY}.json",data)
