"""A paired comparison of test writers that also judge how tests teach."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import unique_teacher as t
from .domain import HERE,seed

KEY=9095
B=1536
J=448
K=6
NAMES=("live","fixed","first","qwen","search")
SLOTS=20*(2*B+5*J)
SOURCES=("UNIQUE_TRAIN.md","unique_train.py","unique_teacher.py","unique_reset.py",
         "unique.cpp","unique.py","unique_law.py","unique_screen.py",t.screen.menu.OUT.name)


def hashes():
    return {f:sha256((HERE/f).read_bytes()).hexdigest() for f in SOURCES}


def search(gen,pack,book,current,mode):
    # A fixed search procedure evaluates 24 edits. Each lab tests two edits.
    rng=np.random.default_rng(seed(KEY,"search",gen))
    n=B//12
    scores=[]
    calls=0
    options=[]
    records=[]
    for i in range(12):
        sl=slice(i*n,(i+1)*n)
        panel=t.Cases(pack.n,pack.t,pack.truth[sl],pack.noise[sl])
        source=current if i%2 else book.start
        jump=book.combine(np.r_[0.,rng.normal(size=32)])
        jump*=([.1,.25,.5][i//4]/np.linalg.norm(jump))
        edits=[source+jump,source-jump]
        traces=[panel.rollout(book,w) for w in edits]
        y,record=t.compare(panel,traces,mode)
        options.extend(edits)
        scores.extend(y.mean(1))
        calls+=record["calls"]
        records.append(record)
    chosen=np.argsort(-np.array(scores),kind="stable")[:4]
    return [current,*[options[i] for i in chosen]],dict(calls=calls,shortlist=chosen.tolist(),trials=records)


def experiment(mode):
    book=t.Book.read("source")
    paths={name:[book.start] for name in NAMES}
    archives={name:[] for name in NAMES}
    log=[]
    qwen=book.source_rule(22)
    start=perf_counter()
    for g in range(1,K+1):
        key=(KEY,"lesson",g)
        panel=t.cases(key,B)
        lesson,decision={},{}
        for name in paths:
            current=paths[name][-1]
            if name=="search":
                opts,info=search(g,panel,book,current,mode)
            else:
                judge={"live":current,"fixed":book.start,"first":paths[name][int(g>1)],
                       "qwen":qwen}[name]
                x,y,info=t.lessons(key,panel,book,judge,mode)
                archives[name].append((x,y))
                opts=t.candidates(book,current,archives[name])
            new,pick=t.jury((KEY,"jury",g),J,book,opts,mode)
            if info["calls"]+pick["calls"]>SLOTS:
                raise ArithmeticError("training budget")
            lesson[name]=info
            decision[name]=pick
            paths[name].append(new)
        if len({lesson[name]["contrast"] for name in NAMES[:-1]})!=1:
            raise ArithmeticError("changed comparison")
        if g==1 and not all(np.array_equal(paths[n][1],paths["live"][1]) for n in ("first","fixed")):
            raise ArithmeticError("initial pairing")
        log.append(dict(lesson=lesson,decision=decision))
        print(mode,g,[r["chosen"] for r in decision.values()],round(perf_counter()-start,2),flush=True)
    return dict(key=KEY,mode=mode,log=log,paths={n:np.stack(v).tolist() for n,v in paths.items()},
                hashes=hashes(),seconds=perf_counter()-start)


def path(mode):
    if mode not in ("strong","union","posterior"):
        raise ValueError(mode)
    return HERE/f"unique-{mode}-fit-{KEY}.json"


if __name__=="__main__":
    import sys
    mode,=sys.argv[1:]
    if path(mode).exists():
        raise FileExistsError(path(mode))
    data=experiment(mode)
    with path(mode).open("x") as f:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f)
