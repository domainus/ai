"""Six revisions using the current search program as its own editor."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import breed as op, breed_outer as out
from .domain import HERE

KEYS = (9022,9023)
MODES = ("strong","blind")
ARMS = ("live","static","first","linear","rank","elite","best")
SWAPS = ("origin","one","transplant","origin_mix","one_mix")
RESULT = HERE/"breed-fit-9022.json"


def take(point,indices):
    return op.Point(point.x[indices],point.velocity[indices],point.stall[indices])


def begin(book,key):
    x = out.home(key,len(book))
    zero = op.mixture(x,book)[0]
    return dict(point=op.initial(np.repeat(x,len(ARMS),axis=0)),zero=zero,one=zero,grid=zero,
                records=[],path=[zero.tolist()])


def advance(study,other,key,g,book,mode):
    current,zero,one = [study[x] for x in ("point","zero","one")]
    data = out.practice(key,g)
    noise = out.perturb(key,g,len(book))
    late = g>3
    live = op.mixture(current.x[0],book)
    teachers = [live,zero,one,*map(op.static,("G431","R431","E431","W431"))]
    roles = list(ARMS)
    if g>=3:
        roles.extend(SWAPS)
        teachers.extend([zero,one,other,zero,one])
    state = take(current,list(range(len(ARMS)))+[0]*(len(roles)-len(ARMS)))
    teachers = np.stack(teachers)
    radii = None
    if g>=3:
        # Last two rows get precisely the live probes, only recombination changes.
        which,_ = op.propose(state,teachers,np.broadcast_to(noise,(len(roles),*noise.shape)),late)
        radii = which[:,-3].copy()
        radii[-2:] = radii[0]
    point,trace = out.edit(data,state,teachers,noise,late,book,mode,
                           winner=[roles.index("best")],radii=radii)
    if g>=3 and not all(trace[0]["fitness"][:-1]==x["fitness"][:-1] for x in trace[-2:]):
        raise ArithmeticError("intervention mismatch")
    study["point"] = take(point,slice(0,len(ARMS)))
    if g==1:
        study["one"] = op.mixture(point.x[0],book)
    study["grid"],control = out.grid(data,study["grid"],g,mode)
    rec = {name:entry for name,entry in zip(roles,trace,strict=True)}
    rec["grid"] = dict(control,rule=study["grid"].tolist())
    study["records"].append(rec)
    study["path"].append(op.mixture(point.x[0],book).tolist())


def train(mode,book):
    runs = [begin(book,key) for key in KEYS]
    for g in range(1,7):
        frozen = [np.array(run["path"][-1]) for run in runs]
        for j,(key,study) in enumerate(zip(KEYS,runs,strict=True)):
            advance(study,frozen[1-j],key,g,book,mode)
            print(mode,key,g,study["records"][-1]["live"]["kept"],flush=True)
    return {str(k):dict(path=s["path"],records=s["records"]) for k,s in zip(KEYS,runs,strict=True)}


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    start = perf_counter()
    paths = sorted(HERE.glob("breed*.py"))+[op.OUT,HERE/"BREED.md"]
    hashes = {p.name:sha256(p.read_bytes()).hexdigest() for p in paths}
    model = out.books()[0]
    fits = {mode:train(mode,model) for mode in MODES}
    with RESULT.open("x") as f:
        print(json.dumps(dict(fits=fits,hashes=hashes,seconds=perf_counter()-start),
                         allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    main()
