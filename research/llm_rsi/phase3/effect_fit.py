"""Score identical interventions by direct utility or by a fresh optimizer's gain."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import effect_panel as panel, tutor_effect as fx
from .domain import HERE, seed

KEYS=(9031,9032)
STEPS=6
LEVELS=("strong","blind")
JOBS=("edit","direct")
ARMS=("live","zero","first",*fx.HAND,"pick")
SWAPS=("old","first_swap","peer","objective")
LOCK=HERE/"effect-fit-9031.json"


def start(key):
    u=panel.starting(key,48,8)
    return dict(x=[],y={o:[] for o in JOBS},turns=[],zero=u,
                states={o:{name:u for name in ARMS} for o in JOBS},
                first={o:u for o in JOBS})


def agenda(a):
    return np.flatnonzero(a).tolist()


def offers(d,o,teacher,peer,g):
    old=d["states"][o]
    fixed=np.eye(len(fx.HAND))
    principals=np.vstack([old["live"],d["zero"],d["first"][o],np.zeros((len(fixed),48))])
    if g>=3:
        principals=np.vstack([principals,d["zero"],d["first"][o],peer])
    controls=np.zeros((len(principals),len(fixed)))
    controls[3:3+len(fixed)]=fixed
    choice=fx.top(np.column_stack([principals,controls])@teacher[o],8)
    proposal=dict(zip(ARMS[:-1],choice[:len(ARMS)-1],strict=True))
    proposal["pick"]=d["x"][-1][d["y"][o][-1].argmax()]
    if g>=3:
        proposal.update(zip(SWAPS[:3],choice[len(ARMS)-1:],strict=True))
        other=JOBS[1-JOBS.index(o)]
        proposal["objective"]=fx.top(old["live"]@teacher[other][:48],8)
        for name,twin in [("old","zero"),("first_swap","first")]:
            if not np.array_equal(proposal[name],proposal[twin]):
                raise ArithmeticError("archive disagreement")
    return proposal


def advance(d,peers,key,g,mode,builder,school):
    learn=panel.trial(seed(key,g,"learn"),5,builder,school,mode)
    judge=panel.trial(seed(key,g,"approve"),5,builder,school,mode)
    x=fx.interventions(seed(key,g,"donor"),1,48,8)[0]
    d["x"].append(x)
    scores=learn(x)
    for o in JOBS:
        d["y"][o].append(scores[o])
    grand=np.concatenate(d["x"])[None]
    history=np.stack([np.concatenate(d["y"][o]) for o in JOBS])
    base=np.vstack([builder,fx.rules()])
    effect=fx.run(np.repeat(grand,2,0),history,base)
    teacher=dict(zip(JOBS,effect,strict=True))
    receipt=dict(tests=[agenda(xi) for xi in x],feedback={k:v.tolist() for k,v in scores.items()})
    for o in JOBS:
        current=d["states"][o]
        proposal=offers(d,o,teacher,peers[o],g)
        anchor=np.stack([current[n] if n in current else current["live"] for n in proposal])
        pairs=np.stack([anchor,np.stack(list(proposal.values()))],1)
        rewards=judge(pairs.reshape(-1,48))
        trace={}
        for i,(name,p) in enumerate(proposal.items()):
            table={k:v[2*i:2*i+2].tolist() for k,v in rewards.items()}
            accepted=table[o][1]>table[o][0]
            next_program=p if accepted else anchor[i]
            if name in current:
                current[name]=next_program
            trace[name]=dict(offer=agenda(p),kept=accepted,jury=table,program=agenda(next_program))
        if g==1:
            d["first"][o]=current["live"]
        receipt[o]=trace
    d["turns"].append(receipt)


def train(mode):
    studies=[start(k) for k in KEYS]
    builder,school=fx.source("builder"),fx.source("school")
    for g in range(1,STEPS+1):
        before=[{o:d["states"][o]["live"].copy() for o in JOBS} for d in studies]
        for j,(key,d) in enumerate(zip(KEYS,studies,strict=True)):
            advance(d,before[1-j],key,g,mode,builder,school)
            print(mode,key,g,*[d["turns"][-1][o]["live"]["kept"] for o in JOBS],flush=True)
    return {str(key):dict(initial=agenda(d["zero"]),steps=d["turns"])
            for key,d in zip(KEYS,studies,strict=True)}


def main():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    t=perf_counter()
    files=["effect_fit.py","effect_panel.py","tutor_effect.py","tutor_menu.py","breed_sql.py",
           "domain.py","EFFECT.md",fx.gen.OUT.name]
    hashes={x:sha256((HERE/x).read_bytes()).hexdigest() for x in files}
    result={mode:train(mode) for mode in LEVELS}
    with LOCK.open("x") as f:
        print(json.dumps(dict(hashes=hashes,trajectories=result,seconds=perf_counter()-t),
                         separators=(",",":"),allow_nan=False),file=f)


if __name__=="__main__":
    main()
