"""Does a better algorithm for building the search programs survive a handoff?"""

from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import selftree as st,selftree_data as dt,selftree_qwen as lm
from .domain import seed,HERE

TRAIN,RESET,TEST=9303,9304,9305
OUT=HERE/f"selftree-{TEST}.json"
LADDER=(44,48,52,56,60,64)
K=(1,4,16)
START="hard_gini2"
EVAL=64
TAPES=16
STEPS=6
FIXED=("frozen","direct","entropy","first","replay")
FILES=["selftree.cpp","selftree.py","selftree_qwen.py","selftree_data.py",
       "selftree_trial.py","SELFTREE.md","domain.py",lm.OUT.name]


def predict(code,x):
    """Independent vectorized execution of a heap tree."""
    j=np.zeros(len(x),int)
    for _ in range(len(code).bit_length()):
        tests=code[j]
        branch=np.flatnonzero(tests>=0)
        if not len(branch):
            return -1-tests
        j[branch]=2*j[branch]+1+x[branch,tests[branch]]
    raise ValueError("unterminated tree")


def compile_forest(pairs,tests,key,policy):
    """Return fresh code, with no inherited votes, counters, or teacher examples."""
    start=perf_counter()
    check=dt.evaluate(tests,pairs[:64]).reshape(-1,len(tests))
    rows,work,score=[],np.zeros(5,np.int64),[]
    for i,job in enumerate(dt.lessons(pairs[64:],tests,key,30,3,192)):
        trees,out=job.run([seed(key,i,"compile")],policy,4)
        work+=out[0]
        if out[0,0]==1:
            y=predict(trees[0],check)
            score.append(int(y[::2].sum())-int(y[1::2].sum()))
            rows.append(trees[0])
    if len(rows)<32:
        raise ArithmeticError("too few exact rules to replace the committee")
    work[0]=len(rows)
    winners=np.argsort(-np.array(score),kind="stable")[:32]
    trees=np.stack(rows)[winners]
    out=st.Forest(tests,trees)
    return out,dict(work=work.tolist(),seconds=perf_counter()-start,
                    valid=float(.5+np.array(score)[winners].mean()/128),
                    programs=trees.tolist(),tests=tests.tolist())


def fit(full):
    history=[]
    live=[START]
    arms={}
    for i in range(STEPS):
        key=[TRAIN,i]
        pairs,cost=dt.school(full,key)
        tests=dt.menu(full,[key,"write"])
        row=dict(school=cost)
        def build(name,teacher,menu=tests):
            arms[name],row[name]=compile_forest(pairs,menu,key,teacher)
        build("live",live[-1])
        build("frozen",START)
        build("first",live[min(i,1)])
        build("entropy","hard2")
        build("direct",arms.get("direct",START),dt.menu(full,key,True))
        build("replay",live[max(0,i-2)])
        history.append(row)
        live.append(arms["live"])
        print("round",i+1,len(pairs),{a:row[a]["work"][0] for a in arms},flush=True)
    parents={f"g{i}":p for i,p in enumerate(live)}
    parents.update({a:arms[a] for a in FIXED})
    parents.update(hard2="hard2",errors="hard_errors2",square="square")
    return parents,history


def reset(full,parents):
    pairs,cost=dt.school(full,RESET)
    tests=dt.menu(full,[RESET,"write"])
    children,book={},dict(school=cost)
    for name,teacher in parents.items():
        children[name],book[name]=compile_forest(pairs,tests,RESET,teacher)
    return children,book


def rates(hist):
    return [sum(n*(1-comb(TAPES-z,k)/comb(TAPES,k)) for z,n in enumerate(hist))/sum(hist)
            for k in K]


def panel(full):
    roots,stats=dt.scout(TEST,640)
    jobs=[]
    ceiling=[]
    for n in LADDER:
        suite=list(dt.lessons(roots,dt.menu(full,[TEST,"write"]),TEST,n,4,EVAL))
        rows=np.stack([job.run([0],START,20000)[1][0] for job in suite])
        if (rows[:,0]<0).any():
            raise ArithmeticError("incomplete feasibility census")
        ceiling.append(rows.sum(0).tolist())
        jobs.append(suite)
    return jobs,dict(work=stats.tolist(),tasks=len(roots),ceiling=ceiling)


def measure(policy,jobs):
    begin=perf_counter()
    answers=[]
    work=np.zeros(5,np.int64)
    for n,suite in zip(LADDER,jobs):
        hits=[]
        for i,job in enumerate(suite):
            rng=np.random.default_rng(seed(TEST,n,i,"attempt"))
            _,count=job.run(rng.bit_generator.random_raw(TAPES),policy,8,retry=True)
            hits.append(int((count[:,0]==1).sum()))
            work+=count.sum(0)
        answers.append(hits)
    rs=np.array([rates(np.bincount(a,minlength=TAPES+1)) for a in answers])
    star=[max((n for n,s in zip(LADDER,v) if s>=.5),default=0) for v in rs.T]
    work[0]=int(np.sum(answers))
    return dict(work=work.tolist(),seconds=perf_counter()-begin,hits=answers,
                pass_k=rs.mean(0).tolist(),star=star)


def screen(rows):
    def score(a):
        return rows[a]["pass_k"][0]
    gains=np.diff([score(f"g{i}") for i in range(STEPS+1)])
    base=["g0","g1",*FIXED,"hard2","errors","square"]
    return dict(growth=bool((gains>=.005).sum()>=3 and (gains[-2:]>=.005).any()),
                margin=score("g6")>=max(map(score,base))+.02,
                frontier=rows["g6"]["star"][0]>max(rows[a]["star"][0] for a in ("g0","frozen")),
                retries=all(rows["g6"]["pass_k"][j]>=max(rows[a]["pass_k"][j]
                             for a in base) for j in (1,2)))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    st.native()
    begin=perf_counter()
    full=lm.bank()
    parents,history=fit(full)
    children,book=reset(full,parents)
    jobs,meta=panel(full)
    print("feasible",[c[0] for c in meta["ceiling"]],flush=True)
    result={}
    for role,policies in (("parent",parents),("child",children)):
        rows={}
        for name,policy in policies.items():
            r=measure(policy,jobs)
            rows[name]=r
            print(role,name,*[round(v*100,2) for v in r["pass_k"]],r["star"],flush=True)
        checks=screen(rows)
        print(checks,flush=True)
        result[role]=dict(rows=rows,checks=checks)
    record=dict(keys=[TRAIN,RESET,TEST],ladder=LADDER,history=history,book=book,meta=meta,
                result=result,seconds=perf_counter()-begin,
                sources={f:sha256((HERE/f).read_bytes()).hexdigest() for f in FILES})
    with OUT.open("x") as f:
        print(json.dumps(record,sort_keys=True,allow_nan=False),file=f)


if __name__=="__main__":
    main()
