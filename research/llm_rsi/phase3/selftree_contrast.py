"""Public 48C. Separate contradiction, depth, search and downstream ranking."""

from collections import Counter
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import selftree as t,selftree_data as d,selftree_qwen as q,selftree_trial as tr
from .domain import HERE,seed


KEYS=(9307,9308)
OUT=HERE/"selftree-contrast-9308.json"
STYLE=("uniform","top_hit","top_miss","both")
CASES=((30,3,3),(54,4,8))


def structure(code,i=0):
    k=code[i]
    return k if k<0 else (k,structure(code,2*i+1),structure(code,2*i+2))


def overlap():
    book=json.loads(tr.OUT.read_text())["book"]
    counts={s: Counter(map(structure,v["programs"])) for s,v in book.items() if s!="school"}
    return {s:sum((c & counts["g6"]).values()) for s,c in counts.items()}


def panel(bank,key,count):
    raw,work=d.scout(key,512)
    menu=d.menu(bank,[key,"write"])
    rows=[]
    for n,h,limit in CASES:
        for job in d.lessons(raw,menu,key,n,h,count):
            idx=np.flatnonzero((job.cols>0)&(job.cols!=job.rows))
            x=d.percentiles(job.cues()[idx])
            stats=np.stack([job.run([1],tr.START,limit,root=j)[1][0] for j in idx])
            rows.append((x,stats[:,0]==1))
            work[1:]+=stats[:,1:].sum(0)
            work[0]+=len(idx)
    return rows,work


def collect(rows,style,key):
    rng=np.random.default_rng(seed(key,"contrast"))
    pairs=[]
    for x,y in rows:
        if not y.any() or y.all():
            continue
        # Couple both tiebreaks, including when the other side changes.
        u=rng.random(len(x))
        a=x[:,12]+1e-7*u
        def take(valid,top):
            return x[np.argmax(np.where(valid,a if top else u,-1))]
        pairs.append([take(y,style in ("top_hit","both")),take(~y,style in ("top_miss","both"))])
    return np.array(pairs)[rng.permutation(len(pairs))]


def cases(pairs,menu,key):
    hold=d.evaluate(menu,pairs[:48]).reshape(-1,len(menu))
    status=[]
    trees=[]
    work=np.zeros(5,np.int64)
    for i,job in enumerate(d.lessons(pairs[48:],menu,key,30,3,192)):
        clash=(job.x[::2,None,:]==job.x[None,1::2,:]).all(-1).any()
        tree,s=job.run([seed(key,i,"compile")],tr.START,4)
        work+=s[0]
        if s[0,0]==1:
            assert not clash
            status.append("fit")
            trees.append(tree[0])
        elif clash:
            status.append("conflict")
        else:
            # At most 1 + 2*64 nonpure nodes in a depth-three call.
            _,result=job.run([0],tr.START,129)
            assert result[0,0]>=0
            status.append("fuel" if result[0,0]==1 else "depth")
    work[0]=len(trees)
    score=[]
    for code in trees:
        y=tr.predict(code,hold)
        score.append(int(y[::2].sum())-int(y[1::2].sum()))
    top=np.argsort(-np.array(score),kind="stable")[:32]
    return np.asarray(trees)[top],dict(status=status,work=work.tolist(),validation=score)


def best(z,y):
    mask=np.rint(z*1e7)==np.rint(z.max()*1e7)
    return int(y[mask].sum()),int(mask.sum())


def evaluate(rows,menu,trees):
    coded=np.concatenate([x for x,_ in rows])
    x=d.evaluate(menu,coded)
    bonus=np.mean([tr.predict(code,x) for code in trees],axis=0) if len(trees) else np.zeros(len(x))
    out=[]
    off=0
    for x,y in rows:
        base=x[:,12]
        a,b=best(base,y)
        c,e=best(base+.5*bonus[off:off+len(y)],y)
        out.append([int(y.sum()),len(y),a,b,c,e])
        off+=len(y)
    return out


def main():
    if OUT.exists() or not __debug__:
        raise RuntimeError("need a new output and active checks")
    t.native()
    start=perf_counter()
    bank=q.bank()
    by_key={}
    for key in KEYS:
        train,w=panel(bank,[key,"train"],288)
        test,z=panel(bank,[key,"test"],192)
        menu=d.menu(bank,[key,"write"])
        log=dict(work=(w+z).tolist(),rows={})
        for style in STYLE:
            pairs=collect(train,style,key)
            codes,stats=cases(pairs,menu,key)
            stats.update(survivors=len(codes),scores=evaluate(test,menu,codes))
            log["rows"][style]=stats
            y,n,a,b,c,e=np.array(stats["scores"]).T
            print(key,style,Counter(stats["status"]),len(codes),len(pairs),
                  np.round([np.mean(y>0),np.mean(a/b),np.mean(c/e)],5),flush=True)
        by_key[key]=log
    files=tr.FILES+[tr.OUT.name,"selftree_contrast.py"]
    rec=dict(overlap=overlap(),runs=by_key,seconds=perf_counter()-start,
             sources={f:sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    print(rec["overlap"])
    with OUT.open("x") as f:
        print(json.dumps(rec,sort_keys=True,allow_nan=False),file=f)


if __name__=="__main__":
    main()
