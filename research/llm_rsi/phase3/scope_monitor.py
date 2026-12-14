"""37A public release assay. Assignment runs only on the pupil and frozen embeddings."""

import json
from math import comb
from time import perf_counter
import numpy as np

from .scope_trial import h,HERE,FIT,enc,sources,write

KEY=9116
TRANSFER=9117
B=336
LADDER=(4,6,8,12,16)
PER=192
RESETS=2
TRIES=16
NOISE=.01
FIXED=("first","start","price","once","fixed","plug","easy","manual","flat")
RATES=np.array([[1.-comb(TRIES-c,r)/comb(TRIES,r) for r in (1,4,16)]
                for c in range(TRIES+1)])


def benchmark(key):
    for n in LADDER:
        ref,new,y=h.task.roster(key,[7],n,PER)
        rng=np.random.default_rng(h.task.seed("tries",key,n))
        yield ref,new,y,rng.gumbel(size=(PER,TRIES,n,n))*NOISE


def test(scores,y,noise):
    greedy=h.task.decode(scores)
    out=h.task.decode(scores[:,None]+noise)
    ok=(out==y[:,None]).all(-1)
    accept=(out==scores.argmax(-1)[:,None]).all(-1)
    # Packed run outcomes preserve paired same-vendor contrasts.
    def pack(bits):
        return np.packbits(bits,bitorder="little").tobytes().hex()
    return dict(ok=pack(ok),accept=pack(accept),greedy=pack((greedy==y).all(-1)),
                hit=RATES[ok.sum(1)].mean(0).tolist(),correct=float((out==y[:,None]).mean()),
                gap=float(accept.mean()-ok.mean()),invalid=float((accept&~ok).mean()),
                map=float((greedy==y).all(1).mean()))


def measure(kernel,pairs,exam):
    students=[h.m.metric(kernel,a,4.,True) for a in pairs]
    rows=[]
    for ref,new,y,noise in exam:
        batches=np.array_split(np.arange(len(y)),len(students))
        scores=np.concatenate([score(ref[ix],new[ix]) for score,part in zip(students,batches,strict=True)
                              for ix in np.array_split(part,(len(part)+31)//32)])
        rows.append(test(scores,y,noise))
    main=np.mean([x["hit"] for x in rows],0)
    d=max([0]+[n for n,r in zip(LADDER,rows,strict=True) if r["hit"][0]>=.5])
    means={k:float(np.mean([x[k] for x in rows])) for k in ("map","correct","gap","invalid")}
    return dict(ladder=rows,d=d,hit=main.tolist(),**means)


def writers(runs):
    live=runs["live"]
    for g in range(h.DEPTH+1):
        yield f"g{g}",h.snapshot(live,g)
    for arm,run in runs.items():
        if arm!="live":
            yield arm,h.snapshot(run,h.DEPTH)
    # Identical solver at each public intervention. Replace only the learned writer.
    for g in (2,4,6):
        for alt,idx in (("initial",0),("first",1),("previous",g-1)):
            if g>2 or alt!="previous":
                yield f"{alt}{g}",h.snapshot(live,g,idx)


def teach(kernels,writer,mode,panels):
    pairs=[]
    detail=[]
    for panel in panels:
        acquired,_,book=writer.teach(kernels,panel,mode,B)
        pairs.append(acquired.tolist())
        detail.append(h.summarize(panel[2],book))
    return pairs,detail


def matched(scores):
    # Keep a deterministic uniform subset from each book, independently of service replies.
    names=("g6",*FIXED)
    size=np.min([[len(r) for r in scores[name]] for name in names],axis=0)
    rng=np.random.default_rng(h.task.seed("truncate",TRANSFER))
    ranks=[rng.random(max(map(len,d))) for d in zip(*scores.values(),strict=True)]
    for name in names:
        yield name,[[book[i] for i in np.argsort(r[:len(book)])[:m]]
                    for book,r,m in zip(scores[name],ranks,size,strict=True)]


def group(kernel,examples,exam):
    return {name:measure(kernel,books,exam) for name,books in examples}


def gate(rows,reset):
    line=[rows[f"g{g}"] for g in range(7)]
    first,last=line[0],line[-1]
    ctl=[rows[a] for a in FIXED]
    gains=np.diff([q["hit"][0] for q in line])
    tests=dict(growth=bool((gains>=.002).sum()>=3 and max(gains[-2:])>=.002),
               rung=last["d"]>first["d"],
               margin=all(last["hit"][i]>=max(q["hit"][i] for q in [first,*ctl])+.01
                          for i in (0,1)),
               support=last["hit"][2]>=max(q["hit"][2] for q in [first,*ctl]),
               greedy=last["map"]>=max(q["map"] for q in [first,*ctl]),
               accepted=last["invalid"]<=.05)
    if reset:
        tests["swap"]=sum(line[g]["hit"][0]>=.005+max(rows[a+str(g)]["hit"][0]
            for a in ("initial","first","previous")) for g in (4,6))==2
    return tests


def monitor(kernels,student,exam,runs,mode,panels):
    t=perf_counter()
    teachers=dict(writers(runs))
    base=group(kernels[0],((name,[w.examples]) for name,w in teachers.items()
                          if name in h.ARMS or name.startswith("g")),exam)
    lessons={}
    trace={}
    for name,w in teachers.items():
        lessons[name],trace[name]=teach(kernels,w,mode,panels)
    reset=group(student,lessons.items(),exam)
    equal=group(student,matched(lessons),exam)
    info={}
    for name,summary in trace.items():
        total=sum(len(d["answer"]) for d in summary)
        wrong=sum(d["errors"] for d in summary)
        info[name]=dict(matches=total,wrong=wrong,bits=B*len(summary))
    verdict=dict(direct=gate(base,False),reset=gate(reset,True))
    reported=dict(direct=base,reset=reset,equal=equal,teaching=info,gate=verdict)
    print(mode,verdict)
    return dict(**reported,seconds=perf_counter()-t),trace


def main():
    h.m.check()
    data=json.loads(FIT.read_bytes())
    if data["sources"]!=sources():
        raise ValueError("practice changed")
    kernels=[h.m.features(i) for i in (4,10)]
    student=h.m.features(2)
    exam=list(benchmark(KEY))
    panels=[h.public((TRANSFER,i),[5,6],B) for i in range(RESETS)]
    for mode,runs in data["runs"].items():
        result,detail=monitor(kernels,student,exam,runs,mode,panels)
        side=HERE/f"scope-tests-{mode}-{TRANSFER}.json"
        write(side,detail)
        write(HERE/f"scope-read-{mode}-{KEY}.json",
              dict(fit=enc.digest(FIT),tests=enc.digest(side),**result))


if __name__=="__main__":
    main()
