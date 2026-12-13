"""Active SQL test writers propose revisions to their own instructions."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import write_rule as r, write_sql as w
from .domain import seed, HERE

KEY=9052
OUT=HERE/f"write-fit-{KEY}.json"
ARMS=("live","static","first","ridge","vote","pick","flat")
INTERVENTIONS=("zero","one","read_old","probe_old")
MODES=("strong","blind")
FIT=(3,4,5,6,7,8)*4
K=6


def encode(x):
    return np.packbits(x,axis=-1).tobytes().hex()


def decode(word):
    x=np.unpackbits(np.frombuffer(bytes.fromhex(word),np.uint8)).astype(bool)
    if x.shape!=(64,):
        raise ValueError("length")
    return x


def read(rule,initial,x,y):
    old=np.zeros((1,len(initial)))
    for i in range(0,x.shape[1]+1,r.WIDTH):
        old=r.decide(rule[None],initial[None],old,x[:,:i],y[:,:i])
    return np.where(old[0]==0,initial,old[0]>0)


def challenge(teacher,start,noise,bank,book,mode,method="adaptive"):
    def callback(x):
        return w.grade(r.activate(x[0],book),bank,mode)[None]
    proposal,x,y=r.run(teacher[None],r.Tape(start[None],noise),callback,
                       strength=0 if method in ("pick","flat") else r.GUIDE)
    if method=="pick":
        proposal[0]=x[0,y[0].argmax()]
    if method=="flat":
        a=x[0]*2.-1
        a-=a.mean(0)
        z=a.T@np.linalg.solve(a@a.T+(len(a)/4)*np.eye(len(a)),y[0]-y[0].mean())
        proposal[0]=np.where(z==0,start,z>0)
    return proposal[0],x,y


def record(start,offer,x,y,bank,book,mode):
    initial,tested=w.grade(r.activate(np.stack([start,offer]),book),bank,mode)
    return dict(start=encode(start),offer=encode(offer),initial=initial,tested=tested,
                kept=bool(tested>initial),end=encode(offer if tested>initial else start),
                trials=[encode(q) for q in x[0]],scores=y[0].tolist())


def fit(mode):
    book=r.load("live")
    initial=r.tape(seed(KEY,"start"),1,r.N).initial[0]
    zero=r.activate(initial,book)
    first=zero
    states={name:initial for name in ARMS}
    logs=[]
    for g in range(1,K+1):
        bank=w.school(seed(KEY,"proposals",g),52,FIT)
        jury=w.school(seed(KEY,"jury",g),52,FIT)
        noise=r.tape(seed(KEY,"probes",g),1,r.N).noise
        live=r.activate(states["live"],book)
        teachers=dict(live=live,static=zero,first=first,ridge=r.hand("R"),vote=r.hand("C"),
                      pick=r.hand("B"),flat=r.hand("R"))
        log={}
        for name,teacher in teachers.items():
            start=states[name]
            offer,x,y=challenge(teacher,start,noise,bank,book,mode,name)
            log[name]=record(start,offer,x,y,jury,book,mode)
            if name=="live" and g>=3:
                if not np.array_equal(read(live,start,x,y),offer):
                    raise ArithmeticError("replay")
                log["read_old"]=record(start,read(zero,start,x,y),x,y,jury,book,mode)
                for label,other in (("zero",zero),("one",first)):
                    alt,u,v=challenge(other,start,noise,bank,book,mode)
                    log[label]=record(start,alt,u,v,jury,book,mode)
                    if label=="zero":
                        log["probe_old"]=record(start,read(live,start,u,v),u,v,jury,book,mode)
        states={k:decode(log[k]["end"]) for k in ARMS}
        if g==1:
            first=r.activate(states["live"],book)
        print(mode,g,[round(log[a]["tested"],4) for a in ARMS],flush=True)
        logs.append(log)
    return logs


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    t=perf_counter()
    runs={m:fit(m) for m in MODES}
    paths=[r.writer.OUT]+[HERE/f"{n}.py" for n in ("write_rule","write_sql","write_fit",
           "write_menu","breed_sql","domain")]
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in paths}
    with OUT.open("x") as f:
        print(json.dumps(dict(hashes=hashes,runs=runs,key=KEY,seconds=perf_counter()-t),
                         allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    main()
