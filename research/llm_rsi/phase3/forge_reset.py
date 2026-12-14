"""Fresh compiler builds. Every program presented for assessment is checked exactly."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import forge as f, forge_lm as lm, forge_teach as teach
from .domain import HERE, seed

BUILD,READ=9202,9203
ATTEMPTS=16
PER=96
PANELS=((13,288,False),(19,480,True),(9,160,False))


def snapshot():
    trial=json.loads(teach.OUT.read_bytes())
    if trial["key"]!=teach.KEY or set(trial["sources"])!=set(teach.FILES):
        raise ValueError("wrong training run")
    for name,digest in trial["sources"].items():
        if sha256((HERE/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("changed training source "+name)
    policies={"g0":f.START}
    for arm in teach.ARMS:
        w=f.START
        if len(trial["paths"][arm])!=f.ROUNDS:
            raise ValueError("incomplete path")
        for j,step in enumerate(trial["paths"][arm]):
            if arm=="random":
                lines=teach.random_lines(teach.KEY,j)
            else:
                mode="live" if arm in ("live","passive") else "quiet"
                lines=trial["draws"][j][mode]["raw"]
            if step["lines"]!=lines:
                raise ValueError("changed proposals")
            ballot=[*lm.edits(w,lines),f.START]
            vote=np.mean([100*(1-np.array(x["sizes"])/x["base"]) for x in step["practice"]],axis=0)
            w=np.array(step["rule"])
            if (int(vote.argmax())!=step["winner"] or not np.allclose(vote,step["scores"])
                    or not np.allclose(w,ballot[vote.argmax()],atol=1e-12,rtol=0)):
                raise ValueError("changed vote")
            if arm=="live":
                policies[f"g{j+1}"]=w
        if arm!="live":
            policies[arm]=w
    policies.update(frozen=policies["g6"],**{name:name for name in f.FIXED})
    return policies,[x["quiet"]["raw"] for x in trial["draws"]]


def extend(g,bank,n):
    if n<f.WIDTH:
        raise ValueError("deployment narrower than training")
    # Only add distant swaps that were impossible at practice width.
    return bank+f.r.initial(g,n)[len(f.r.initial(g,f.WIDTH)):]


def exams(g,key):
    cases=[]
    for n,t,walk in PANELS:
        words=f.w.programs(("read",key),g,n,t,PER,walk)
        cases.append((words,[f.r.matrix(u,n,g) for u in words]))
    return cases


def grade(g,bank,cases):
    lengths=[]
    for (n,_,_),(words,truth) in zip(PANELS,cases,strict=True):
        out,_=f.r.reduce(g,extend(g,bank,n),words)
        for v,y in zip(out,truth,strict=True):
            if f.r.matrix(v,n,g)!=y:
                raise ArithmeticError("invalid circuit")
        lengths.append(list(map(len,out)))
    return np.array(lengths,dtype="<u2")


def table(g,key,bank):
    """Give lookup all six profiles at once. Use the same initial scoring rule."""
    full=f.full(g,f.WIDTH)
    base=dict(bank)
    candidates=tuple((u,v) for u,v in full if u not in base)
    words=[u for j in range(f.ROUNDS) for u in f.w.programs(("observe",key,j),g,7,72,96)]
    _,h,_,_=f.r.profile(g,bank,words,candidates)
    scores=4*np.log1p(h[len(bank):])-.5*np.array([len(u) for u,v in candidates])
    rng=np.random.default_rng(seed("table-ties",key,g))
    slate=f.select(scores,f.SLOTS*f.ROUNDS,rng.random(len(candidates)))
    return f.w.install(g,bank,[candidates[i] for i in slate])[0],len(candidates)


def local(g,key,j,bank,lines):
    """Fixed 18-way target search. Eight heuristics, anchor, eight plus moves, first minus."""
    book=f.opening(g,key,j,bank,replay=True)
    menu=[*f.FIXED,*lm.edits(f.START,lines)[:10]]
    if len(menu)!=18:
        raise ValueError("wrong slate budget")
    slates=[book.slate(a) for a in menu]
    judge=f.w.programs(("judge",key,j),g,9,160,192)
    # Charge and execute a reference pass just as in source practice.
    base=int(f.lengths(g,bank,judge).sum())
    trial={}
    for s in dict.fromkeys(slates):
        a,drop=book.apply(g,s)
        trial[s]=(a,int(f.lengths(g,a,judge).sum()),drop)
    winner=min(slates,key=lambda s:trial[s][1])
    out,length,drop=trial[winner]
    return out,dict(overlaps=book.pool.pairs,proofs=len(book.pool.options),extra=book.replays,
                    dropped=drop,distinct=len(trial),base=base,final=length)


def build(g,key,policies,lines):
    first=f.r.initial(g,f.WIDTH)
    results={}
    for name,writer in list(policies.items())+[("local",None),("table",None)]:
        begin=perf_counter()
        bank=first
        work=[]
        if name=="table":
            bank,options=table(g,key,bank)
            work.append(dict(proofs=options))
        else:
            for j in range(f.ROUNDS):
                if name=="local":
                    bank,stats=local(g,key,j,bank,lines[j])
                else:
                    bank,stats=f.greedy(g,key,bank,writer,j,frozen=name=="frozen")
                work.append(stats)
        if len(bank)>len(first)+f.SLOTS*f.ROUNDS:
            raise ArithmeticError("too many rules")
        total={k:sum(x.get(k,0) for x in work) for k in set().union(*work) if k!="size"}
        total.update(seconds=perf_counter()-begin,size=len(bank),digest=sha256(repr(bank).encode()).hexdigest())
        results[name]=(bank,total)
    return results


def run(arg):
    g,i=arg
    policies,lines=snapshot()
    key=(BUILD,i)
    f.r.native()
    student=build(g,key,policies,lines)
    cases=exams(g,READ)
    scored={}
    for name,(bank,work) in student.items():
        scored[name]=(grade(g,bank,cases),work)
    if not i:
        for name,bank in (("base",f.r.initial(g,f.WIDTH)),("full",f.full(g,f.WIDTH))):
            scored[name]=(grade(g,bank,cases),dict(size=len(bank)))
    print(g,i,flush=True)
    return arg,scored
