"""Score fresh solvers and width-matched fixed beams on the public depth ladder."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import radius as r, radius_fit as fit, xor as x, xor_search
from .domain import HERE,seed

LADDER=tuple(range(36,79,6))
MAPS=64
TRIES=16
WIDTHS=(1,4,16)
RATE=1-np.array([[comb(TRIES-y,k)/comb(TRIES,k) for k in WIDTHS] for y in range(TRIES+1)])
G=[f"g{i}" for i in range(7)]
FORK=(3,5,6)
BASE=("g0","fixed6","early6","slope","flat","restart","flat0","restart0","next","demo")


def solvers(key):
    src=HERE/f"radius-fit-{key-2}.json"
    reset=HERE/f"radius-reset-{key-1}.json"
    init=json.loads(src.read_bytes())
    run=json.loads(reset.read_bytes())
    if sha256(src.read_bytes()).hexdigest()!=run["source"]:
        raise ValueError("incorrect fit")
    w={"next":[1.6*r.START],"demo":[np.array(run["demo"])]}
    for role in fit.BANKS:
        a=run["actors"][role]
        params=init["banks"][role]
        basis=np.array(params["basis"])
        for name,c in zip(a["names"],a["coefficients"],strict=True):
            w.setdefault(name,[]).extend(r.START+np.array(c)@basis)
        for name,c in params["direct"].items():
            w.setdefault(name+"0",[]).append(r.START+np.array(c)@basis)
    return w,sha256(reset.read_bytes()).hexdigest()


def controls(pool,rows,t,keys):
    out={}
    for mode in ("raw","unique"):
        rates=[]
        work=[]
        for width in WIDTHS:
            def run(idx):
                return xor_search.beam(rows[idx],keys[idx],t,width,mode=="unique")
            ok,words,cost=(np.concatenate(arrays) for arrays in
                           zip(*pool.map(run,np.array_split(np.arange(len(rows)),8))))
            if cost[:,0].max()>width*t or any(not x.check(a,t,x.program(12,q))
                                               for a,q in zip(rows[ok],words[ok])):
                raise ArithmeticError("beam invalid")
            rates.append(float(ok.mean()))
            work.append(cost.sum(0).tolist())
        out[mode]=dict(rates=rates,work=work)
    return out


def evaluate(pool,key,t,w):
    start=perf_counter()
    panel=r.Panel.draw(seed("ladder",key),12,MAPS,t)
    rows=panel.rows
    rng=np.random.default_rng(seed("radius-trials",key,t))
    size=MAPS*TRIES
    trials=r.Panel(rows.repeat(TRIES,0),rng.bit_generator.random_raw(size),
                   rng.integers(0,1<<12,size,dtype=np.uint32),t)
    data={}
    for name in ("g0",*(k for k in w if k!="g0")):
        stats=np.stack(list(pool.map(trials.run,w[name])))
        success=stats[:,:,0].reshape(-1,MAPS,TRIES)
        if name=="g0":
            original=success
        counts=success.sum(2)
        record=dict(hits=counts.tolist(),false=(stats[:,:,1]-stats[:,:,0]).sum(1).tolist(),
                    steps=int(stats[:,:,2].sum()))
        if name in G:
            record.update(lost=int(((success==0)&(original==1)).sum()),
                          gained=int(((success==1)&(original==0)).sum()),
                          lost16=int(((counts==0)&original.any(2)).sum()))
        data[name]=record
    middle=perf_counter()
    beams=controls(pool,rows,t,panel.tapes)
    return dict(data=data,beam=beams,actor_seconds=middle-start,beam_seconds=perf_counter()-middle)


def summarize(ladder,mode):
    rows=[ladder[str(t)] for t in LADDER]
    table={}
    for name in rows[0]["data"]:
        hits=np.array([a["data"][name]["hits"] for a in rows])
        fp=np.array([a["data"][name]["false"] for a in rows])
        rates=RATE[hits].mean((1,2))
        table[name]=dict(rates=rates.mean(0).tolist(),by_t=rates.tolist(),
                         false=(fp.mean(1)/(MAPS*TRIES)).tolist(),
                         by_reset=RATE[hits].mean((0,2)).tolist())
    for name in ("raw","unique"):
        y=np.array([a["beam"][name]["rates"] for a in rows])
        table[name]=dict(rates=y.mean(0).tolist(),by_t=y.tolist())
    for item in table.values():
        item["star"]=max([0]+[t for t,z in zip(LADDER,item["by_t"],strict=True) if z[0]>=.50])
    def rates(k):
        return np.array(table[k]["rates"])
    names=(*BASE,"raw","unique")
    best=np.max([rates(k) for k in names],0)
    a=rates("g6")
    scores=np.array([rates(g)[0] for g in G])
    records=np.flatnonzero(scores[1:]-np.maximum.accumulate(scores)[:-1]>=.005)+1
    swaps=[float(rates(f"g{i}")[0]-max(rates(f"zero{i}")[0],rates(f"lag{i}")[0])) for i in FORK]
    checks=dict(records=len(records)>=3 and int(max(records))>3,
                win=bool(((a-best)>=np.array([.02,.02,0])).all()),
                frontier=table["g6"]["star"]>max(table[k]["star"] for k in names),
                causal=sum(v>=.005 for v in swaps)>=2,
                guard=mode=="exact" or float(np.mean(table["g6"]["false"]))<.10)
    return dict(table=table,best=best.tolist(),records=records.tolist(),swaps=swaps,
                checks=checks,passed=all(checks.values()))


def main(mode):
    key=fit.MODES[mode]+2
    dest=HERE/f"radius-test-{key}.json"
    if dest.exists():
        raise FileExistsError(dest)
    w,src=solvers(key)
    ladder={}
    xor_search.functions()
    with ThreadPoolExecutor(9) as pool:
        for t in LADDER:
            a=ladder[str(t)]=evaluate(pool,key,t,w)
            print(t,round(a["actor_seconds"],2),round(a["beam_seconds"],2),flush=True)
    report=summarize(ladder,mode)
    result=dict(key=key,mode=mode,source=src,ladder=ladder,report=report)
    with dest.open("x") as f:
        print(json.dumps(result,allow_nan=False,separators=(",",":")),file=f)
    print(dest.stat().st_size,report["checks"],report["records"],report["swaps"])
    for name,row in report["table"].items():
        print(name,np.round(100*np.array(row["rates"]),2),row["star"])


if __name__=="__main__":
    import sys
    main(sys.argv[1])
