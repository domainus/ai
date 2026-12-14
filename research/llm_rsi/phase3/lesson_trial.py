"""Public 37B. Separate source learning, apprentice lessons and new vendor scoring."""

from time import perf_counter
import numpy as np

from . import lesson_train as t, lesson_diagnostic as diag, scope_monitor as mon
from .scope_trial import enc,HERE,write,sources
from .scope_validate import check_rates


KEY=9118
TRANSFER=9119
VENDORS=9120
BOOKS=4
CONTROLS=("g0","frozen","first","half","half0","top","random","full","reuse","offline","long","isotropic")
MODULES=("rule","bit","train","diagnostic","trial")


def code():
    paths=[HERE/("lesson_"+s+".py") for s in MODULES]+[HERE/"SCOPE_UPDATE.md",HERE/"scope_validate.py"]
    return {**sources(),**{p.name:enc.digest(p) for p in paths}}


def freeze(rooms,basis,eps):
    programs={}
    record={}
    for arm in t.ARMS:
        path,swaps,run=t.train(rooms,basis,eps,arm)
        record[arm]=run
        if arm=="live":
            programs.update({f"g{i}":w for i,w in enumerate(path)})
        else:
            programs[arm]=path[-1]
        programs.update(swaps)
    programs["isotropic"]=np.eye(t.D,dtype=np.float32)*.5
    for arm in ("first","frozen"):
        assert record[arm]["log"][0]==record["live"]["log"][0]
    assert record["first"]["log"][1]==record["live"]["log"][1]
    return programs,record


def teach(basis,programs,panels,eps,transfer):
    lessons=[]
    trace=[]
    for x in panels:
        book,labels,_=t.school(x,t.EXAMPLES,eps)
        lessons.append(book)
        trace.append(labels.tolist())
    rng=np.random.default_rng(t.h.task.seed("shuffle-edges",transfer))
    variants=dict(shuffle=[(a,rng.permutation(b)) for a,b in lessons],
                  self=[(a,a) for a,b in lessons],empty=[(a[:0],b[:0]) for a,b in lessons])
    books={name:[t.rule.write(basis,book,w) for book in lessons] for name,w in programs.items()}
    for name,altered in variants.items():
        for tag in ("g0","g6"):
            books[name+tag]=[t.rule.write(basis,book,programs[tag]) for book in altered]
    return books,trace


def norm(scores):
    """Assignment-relevant scale after subtracting row and column offsets."""
    diff=scores-scores.mean(-1,keepdims=True)
    return np.linalg.norm(diff-diff.mean(-2,keepdims=True),axis=(1,2),keepdims=True)


def score(basis,books,customers):
    rows=[]
    for ref,new,y,noise in customers:
        part=np.array_split(np.arange(len(y)),len(books))
        scores=np.concatenate([t.rule.predict(t.rule.read(basis,book,new[ix],ref[ix]))
                               for book,ix in zip(books,part,strict=True)])
        rows.append(scores)
    return rows


def evaluate(arrays,customers,scale=None):
    rows=[]
    for i,(x,(_,_,y,noise)) in enumerate(zip(arrays,customers,strict=True)):
        if scale is not None:
            x=x*(scale[i]/norm(x))
        rows.append(mon.test(x,y,noise))
    d=max([0]+[n for n,r in zip(mon.LADDER,rows,strict=True) if r["hit"][0]>=.5])
    stats={k:np.mean([x[k] for x in rows],axis=0).tolist() for k in ("hit","gap","invalid","correct","map")}
    result=dict(ladder=rows,d=d,**stats)
    check_rates(result)
    return result


def compare(rows,adjusted):
    path=[rows[f"g{g}"] for g in range(t.GEN+1)]
    init,end=path[0],path[-1]
    gains=np.diff([v["hit"][0] for v in path])
    ctl=[rows[k] for k in CONTROLS]
    swaps={}
    for g in t.FORK:
        keys=["zero","one"]+(["lag"] if g>3 else [])
        swaps[g]=path[g]["hit"][0]-max(rows[k+str(g)]["hit"][0] for k in keys)
    return dict(growth=bool(np.sum(gains>=.002)>=4 and gains.min()>=-.005 and gains[-2:].sum()>=.005),
                rung=end["d"]>init["d"],
                skill=all(end["hit"][i]>=init["hit"][i]+.02 for i in range(3)),
                margin=all(end["hit"][i]>=max(c["hit"][i] for c in ctl)+.01 for i in (0,1)),
                coverage=end["hit"][2]>=max(c["hit"][2] for c in ctl),
                fixed_scale=adjusted["g6"]["hit"][0]>=max(adjusted[k]["hit"][0] for k in CONTROLS),
                greedy=end["map"]>=max(c["map"] for c in ctl),
                mechanism=end["hit"][0]>=.02+max(rows[k+"g6"]["hit"][0] for k in ("self","shuffle")),
                causal=bool(sum(v>=.005 for v in swaps.values())>=2 and min(swaps.values())>=-.005),
                clean=end["invalid"]<=.05)


def experiment(key,transfer,vendors,mode,basis):
    start=perf_counter()
    eps=t.MODES[mode]
    rooms=[t.classroom(key,g) for g in range(t.GEN)]
    programs,record=freeze(rooms,basis,eps)
    hashes={k:t.digest(v) for k,v in programs.items()}
    frozen=perf_counter()
    history=[programs[f"g{i}"] for i in range(t.GEN+1)]
    quality=diag.test(rooms,basis,eps,history)
    panels=[t.h.public((transfer,i),[5,6],t.EXAMPLES) for i in range(BOOKS)]
    books,trace=teach(basis,programs,panels,eps,transfer)
    assert hashes=={k:t.digest(v) for k,v in programs.items()}
    customers=list(mon.benchmark(vendors))
    rows={}
    adjusted={}
    base=score(basis,books["g0"],customers)
    scale=list(map(norm,base))
    for label,examples in books.items():
        arrays=base if label=="g0" else score(basis,examples,customers)
        rows[label]=evaluate(arrays,customers)
        if label in (*CONTROLS,"g6"):
            adjusted[label]=evaluate(arrays,customers,scale)
    assert rows["emptyg0"]==rows["emptyg6"]
    verdict=compare(rows,adjusted)
    print(mode,verdict,diag.check(quality))
    return dict(keys=[key,transfer,vendors],mode=mode,sources=code(),hashes=hashes,
                fit=record,trace=trace,rows=rows,adjusted=adjusted,diagnostic=quality,
                forecast=diag.check(quality),gate=verdict,
                seconds=dict(train=frozen-start,total=perf_counter()-start))


def main():
    basis=t.rule.load()
    for mode in t.MODES:
        result=experiment(KEY,TRANSFER,VENDORS,mode,basis)
        write(HERE/f"lesson-{mode}-{KEY}.json",result)


if __name__=="__main__":
    main()
