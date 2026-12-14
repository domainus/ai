"""One public reset trial. Store the final length of every checked output."""

import base64
from hashlib import sha256
import json
from math import comb
import multiprocessing
from time import perf_counter
import zlib

import numpy as np

from . import forge_reset as b
from .domain import HERE

OUT=HERE/f"forge-reset-{b.READ}.json"
TRY=(1,4,16)
HITS=np.array([[comb(b.ATTEMPTS,k)-comb(b.ATTEMPTS-h,k) for h in range(b.ATTEMPTS+1)]
               for k in TRY])
DEN=HITS[:,-1]
SHAPE=(len(b.f.TARGET),b.ATTEMPTS,len(b.PANELS),b.PER)


def pack(y):
    if y.dtype!=np.dtype("<u2") or y.shape!=SHAPE:
        raise ValueError("output layout")
    return base64.b64encode(zlib.compress(y.tobytes(),9)).decode("ascii")


def unpack(row):
    return np.frombuffer(zlib.decompress(base64.b64decode(row)),dtype="<u2").reshape(SHAPE)


def rates(base,y):
    """Rows are tasks, columns independent builds. Report fractional success."""
    x=base.astype(np.int64)
    if y.shape!=(len(x),b.ATTEMPTS) or x.ndim!=1:
        raise ValueError("mispaired rows")
    threshold=(100*(x[:,None]-y))//np.maximum(x[:,None],1)
    def rate(d):
        h=(threshold>=d).sum(1)
        return HITS[:,h].sum(1)
    den=DEN*len(x)
    stars=np.zeros(len(TRY),dtype=int)
    for d in range(1,101):
        reached=2*rate(d)>=den
        if not reached.any():
            break
        stars[reached]=d
    return dict(pass6=(rate(6)/den).tolist(),star=stars.tolist(),
                percent=float(100*(1-y.mean()/x.mean())) if x.sum() else 0.)


def stats(base,y):
    def part(index):
        a=base[:,0,index,:].reshape(-1)
        v=y[:,:,index,:].transpose(0,2,3,1).reshape(-1,b.ATTEMPTS)
        return rates(a,v)
    main=part(slice(0,2))
    internal=part(slice(2,3))
    return dict(main=main,internal=internal,
                gap=internal["pass6"][0]-main["pass6"][0],
                uniform=part(slice(0,1)),walk=part(slice(1,2)))


def screen(report):
    v={k:np.array(r["main"]["pass6"]) for k,r in report.items()}
    controls=[k for k in v if k not in ("base","full","g1","g2","g3","g4","g5","g6")]
    if set(controls)!={"g0","local","table","frozen",*b.f.FIXED,*b.teach.ARMS[1:]}:
        raise ValueError("missing baseline")
    best=np.max([v[k] for k in controls],axis=0)
    found=[]
    top=v["g0"][0]
    for i in range(1,7):
        value=v[f"g{i}"][0]
        if value-top>=.005-1e-12:
            found.append(i)
        top=max(top,value)
    star={k:r["main"]["star"][0] for k,r in report.items()}
    tests=dict(growth=len(found)>=3 and max(found)>=5,
               late=bool(v["g6"][0]-v["g2"][0]>=.005-1e-12),
               margin=bool(np.all(v["g6"]-best>=np.array([.02,.01,.01])-1e-12)),
               rung=star["g6"]>max(star["g0"],star["local"]))
    return dict(passed=all(tests.values()),tests=tests,records=found,
                best=[max(controls,key=lambda c:v[c][j]) for j in range(3)],
                margin=(v["g6"]-best).tolist())


def collect():
    start=perf_counter()
    jobs=[(g,i) for i in range(b.ATTEMPTS) for g in b.f.TARGET]
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        result=dict(pool.imap_unordered(b.run,jobs))
    raw={}
    work={}
    for name in result[jobs[0]]:
        rows=[]
        charges=[]
        for g in b.f.TARGET:
            group=[]
            for i in range(b.ATTEMPTS):
                key=(g,0 if name in ("base","full") else i)
                y,cost=result[key][name]
                group.append(y)
                if key[1]==i:
                    charges.append(cost)
            rows.append(group)
        raw[name]=pack(np.array(rows))
        work[name]=charges
    base=unpack(raw["base"])
    report={k:stats(base,unpack(a)) for k,a in raw.items()}
    files=(b.teach.OUT.name,"forge_reset.py","forge_read.py","FORGE.md")
    return dict(build=b.BUILD,read=b.READ,sources={k:sha256((HERE/k).read_bytes()).hexdigest() for k in files},
                shape=SHAPE,checked=sum(len(rows) for rows in work.values())*len(b.PANELS)*b.PER,
                invalid=0,gate=screen(report),report=report,raw=raw,work=work,seconds=perf_counter()-start)


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    data=collect()
    with OUT.open("x") as file:
        print(json.dumps(data,separators=(",",":"),sort_keys=True,allow_nan=False),file=file)
    print(data["gate"],round(data["seconds"],1))
