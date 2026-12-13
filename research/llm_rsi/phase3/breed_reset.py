"""Swap in a stranger's optimizer, train it on public tasks, then reset its solvers."""

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import breed as op, breed_fit as fit, breed_inner as inner, breed_outer as outer
from . import breed_sql as sql, reporting as db
from .domain import HERE, seed

KEY = 9024
SIZES = (2,3,4,5,7,9)
TRIES = 16
OUT = HERE/f"breed-reset-{KEY}.json"
G = tuple(f"g{g}" for g in range(7))
PATHS = fit.ARMS[1:]+("grid",)
DIRECT = outer.FIXED[:4]
TRACKS = ("direct","recipient")


def arms(data):
    book,_ = outer.books()
    panels = dict(zip(G,data["path"],strict=True))
    for g,row in enumerate(data["records"],1):
        for key in fit.SWAPS if g>=3 else ():
            panels[f"{key}{g}"] = op.mixture(np.array(row[key]["x"]),book)
    end = data["records"][-1]
    for name in PATHS:
        panels[name] = end[name]["rule"] if name=="grid" else op.mixture(np.array(end[name]["x"]),book)
    panels.update({h:op.static(h) for h in DIRECT})
    return panels


def recipients(teachers,mode,i):
    key = seed("recipient",KEY,i)
    _,book = outer.books()
    book = book[np.random.default_rng(key).permutation(len(book))]
    original = outer.home(key,len(book))
    state = op.initial(np.repeat(original,len(teachers),axis=0))
    decisions = []
    for g in (1,2,3):
        state,rec = outer.edit(outer.practice(key,g,True),state,teachers,
                               outer.perturb(key,g,len(book)),g==3,book,mode)
        decisions.append([int(v["kept"]) for v in rec])
    return op.mixture(np.vstack([state.x,original]),book),decisions


def restart(i,k):
    key = seed("new-portfolio",KEY,i,k)
    s = sql.shop(key,48,k,20,TRIES*2)
    # Retain one public portfolio per installation. Redraw all search tapes and guesses.
    dup = np.repeat([0,1],TRIES)
    s = replace(s,practice=s.practice[dup],client=s.client[dup])
    rng = np.random.default_rng(seed("sql-execute",key))
    hidden = sql.mask(rng.integers(0,2,(2,s.n),dtype=np.uint8))[dup]
    defaults = sql.mask(rng.integers(0,2,(len(dup),s.n),dtype=np.uint8))
    return s,hidden,defaults


def execute(s,answer,hidden,defaults,job,key):
    """One actual realization. The evaluator knows the bits, the planner only queries."""
    rng = np.random.default_rng(key)
    correct = []
    manifests,words = [],[]
    with closing(db.connect()) as conn:
        for i in range(s.n):
            base = "".join(rng.choice(list("ABCDEF"),size=rng.integers(1,6)))
            obs = db.facts(db.fixture(base))
            clause = db.Spec(tuple((j,obs[j]) for j in (1,2,5)),(3,(int(hidden)>>i)&1))
            queried = (int(answer)>>i)&1
            guess = int(not db.accepted(conn,[clause],[base])) if queried else (int(defaults)>>i)&1
            correct.append(guess==clause.private[1])
            if (int(job)>>i)&1:
                manifests.append(clause)
                words.append(base+"N"*guess)
        ok = db.accepted(conn,manifests,words)
    if not np.array_equal(correct,((answer|~(hidden^defaults))&sql.bits(s.n))!=0):
        raise ValueError("inconsistent calibration")
    return ok


def exam(s,hidden,defaults,programs,mode,check):
    chosen,practice,_ = inner.run(s,programs,mode)
    if not (np.bitwise_count(chosen)==s.cost).all():
        raise ArithmeticError("allocation")
    missing = ~chosen[:,:,None]&s.client[None]
    probability = np.ldexp(1.,-np.bitwise_count(missing).astype(np.int16))
    hits = (missing&(hidden^defaults)[None,:,None])==0
    if (~hits&(missing==0)).any():
        raise ArithmeticError("false certificate")
    a = check%len(programs)
    b = check%len(hidden)
    j = check%s.client.shape[1]
    if hits[a,b,j]!=execute(s,chosen[a,b],hidden[b],defaults[b],s.client[b,j],check):
        raise ArithmeticError("SQLite mismatch")
    counts = hits.reshape(len(programs),2,TRIES,-1).sum(2)
    return counts,practice.mean(1),probability.mean((1,2)),(missing==0).mean((1,2))


def judge(names,teachers,mode):
    collected = {tag:[] for tag in TRACKS}
    actions = []
    for i in range(4):
        optimizers,trace = recipients(teachers,mode,i)
        actions.append(trace)
        for k in SIZES:
            s,h,d = restart(i,k)
            for label,p in zip(TRACKS,(teachers,optimizers),strict=True):
                tab = exam(s,h,d,p,mode,seed(KEY,i,k,label,mode))
                collected[label].append(tab)
        print(mode,"recipient",i,flush=True)
    records = {}
    for tag,pieces in collected.items():
        keys = names if tag=="direct" else names+["unedited"]
        hits,practice,prob,cert = [np.stack(part,axis=1) for part in zip(*pieces,strict=True)]
        table = {}
        for j,key in enumerate(keys):
            raw = hits[j].reshape(4,len(SIZES),2,-1).swapaxes(0,1)
            table[key] = dict(hits="".join("0123456789abcdefg"[c] for c in raw.flat),
                              practice=float(practice[j].mean()),forecast=float(prob[j].mean()),
                              certified=float(cert[j].mean()))
        records[tag] = table
    return dict(scores=records,kept=actions,ordering=names)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    begin = perf_counter()
    data = json.loads(fit.RESULT.read_bytes())
    if not all(sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in data["hashes"].items()):
        raise ValueError("fit drift")
    results = {}
    for mode in fit.MODES:
        results[mode] = {}
        for key,fit_record in data["fits"][mode].items():
            panel = arms(fit_record)
            results[mode][key] = judge(list(panel),np.stack(list(panel.values())),mode)
    paths = [fit.RESULT,HERE/"reporting.py",HERE/"breed_reset.py",HERE/"breed_gate.py"]
    output = dict(key=KEY,hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in paths},
                  results=results,seconds=perf_counter()-begin)
    with OUT.open("x") as f:
        print(json.dumps(output,allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    main()
