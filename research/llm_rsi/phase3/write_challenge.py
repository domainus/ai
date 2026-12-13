"""Post-plan challenge. A fixed merge procedure and a one-revision rewind."""

from hashlib import sha256
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from . import write_fit as f, write_reset as reset
from .domain import seed,HERE

OUT=HERE/"write-challenge-9053.json"


def merge(inputs,callback):
    """Flip 36 distinct coordinates from the best of 12. Merge strict gains."""
    first=inputs.noise[:,:12]>0
    y=callback(first)
    rows=np.arange(len(first))
    best=y.argmax(1)
    base=first[rows,best]
    ridge=f.r.estimates(first,y)[:,1]
    order=np.argsort((2.*base-1)*ridge,axis=1,kind="stable")[:,:36]
    neighbors=np.repeat(base[:,None],36,1)
    idx=rows[:,None],np.arange(36)[None],order
    neighbors[idx]=~neighbors[idx]
    scores=np.concatenate([callback(z) for z in np.split(neighbors,3,axis=1)],axis=1)
    answer=base.copy()
    answer[rows[:,None],order]^=scores>y.max(1,keepdims=True)
    return answer,np.concatenate([first,neighbors],axis=1),np.concatenate([y,scores],axis=1)


def direct(key,mode):
    bank=f.w.school(seed(key,"public"),64,reset.LADDER,reset.TRIES)
    answer,x,y=merge(bank.tape,lambda a:bank.score(a,mode))
    leader=x[np.arange(len(x)),y[:,:12].argmax(1)]
    both=np.stack([leader,answer],axis=1)
    outcomes=(reset.sql.mask(both)^bank.policy[:,None])[:,:,None]&bank.clients[:,None]
    if ((outcomes[:,0]==0)&(outcomes[:,1]!=0)).any():
        raise AssertionError("monotone reports")
    z=seed(key,"merge",mode)
    i,t=z%len(answer),(z//len(answer))%32
    ok=reset.check.execute(SimpleNamespace(n=64),np.uint64(0),bank.policy[i],
                           reset.sql.mask(answer[i]),bank.clients[i,t],z)
    if ok!=(outcomes[i,1,t]==0):
        raise ArithmeticError("SQLite")
    hits=(outcomes==0).reshape(len(reset.LADDER),reset.TRIES,2,32).sum(1)
    return ["".join("0123456789abcdefg"[d] for d in hits[:,j].flat)
            for j in (0,1)]


def edit(key,mode):
    rng=np.random.default_rng(seed(key,"language"))
    book=f.r.load("recipient")[rng.permutation(64)]
    t=f.r.tape(seed(key,"new"),1,64)
    bank=f.w.school(seed(key,"practice"),56,f.FIT)
    jury=f.w.school(seed(key,"jury"),56,f.FIT)
    def call(x):
        return f.w.grade(f.r.activate(x[0],book),bank,mode)[None]
    answer,x,y=merge(t,call)
    rec=f.record(t.initial[0],answer[0],x,y,jury,book,mode)
    program=f.r.activate(f.decode(rec["end"])[None],book)
    return rec,reset.task(key,{"recipient":program},mode)["recipient"][0]


def rewind(run,g,mode):
    # Hold the actual start and reader fixed, rewind probe generation by one revision.
    line=run[g-1]
    current=line["live"]["start"]
    prior=run[g-2]["live"]["start"]
    if current==prior:
        return line["live"]
    book=f.r.load("live")
    bank=f.w.school(seed(f.KEY,"proposals",g),52,f.FIT)
    jury=f.w.school(seed(f.KEY,"jury",g),52,f.FIT)
    noise=f.r.tape(seed(f.KEY,"probes",g),1,64).noise
    start=f.decode(current)
    if prior in (run[0]["live"]["start"],run[0]["live"]["end"]):
        ref=line["zero"] if prior==run[0]["live"]["start"] else line["one"]
        x=np.stack([f.decode(k) for k in ref["trials"]])[None]
        y=np.array(ref["scores"])[None]
    else:
        _,x,y=f.challenge(f.r.activate(f.decode(prior),book),start,noise,bank,book,mode)
    offer=f.read(f.r.activate(start,book),start,x,y)
    return f.record(start,offer,x,y,jury,book,mode)


def challenge(mode,run,raw):
    refs={}
    extra={}
    bank=f.r.load("live")
    for g in range(3,7):
        rec=rewind(run,g,mode)
        installed=rec["end"]
        matched=next((f"g{i+1}" for i,t in enumerate(run) if t["live"]["end"]==installed),None)
        if matched is None:
            matched=next((k+str(g) for k in f.INTERVENTIONS if run[g-1][k]["end"]==installed),None)
        if matched is None:
            extra.setdefault(installed,len(extra))
        refs[g]=dict(record=rec,known=matched)
    teachers=f.r.activate(np.stack([f.decode(h) for h in extra]),bank) if extra else None
    days=[]
    for i,old in enumerate(raw["records"]):
        k=seed(reset.KEY,"recipient",i)
        first,merged=direct(k,mode)
        record,result=edit(k,mode)
        if record["trials"][:12]!=old["edits"][0]["trials"][:12] or record["initial"]!=old["edits"][0]["initial"]:
            raise ValueError("pairing")
        if teachers is not None:
            students,replay=reset.reset(k,teachers,mode)
            measured=reset.task(k,{"recipient":students},mode)["recipient"]
        else:
            replay,measured={},[]
        words={}
        for g,r in refs.items():
            known=r["known"]
            if known:
                row=old["scores"]["recipient"][old["lookup"][raw["lookup"][known]]]
            else:
                row=measured[replay["lookup"][extra[r["record"]["end"]]]]
            words[g]=row["hits"]
        days.append(dict(leader=first,merged=merged,edit=record,result=result,rewinds=words))
    return dict(refs=refs,days=days)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    t=perf_counter()
    fitted=json.loads(f.OUT.read_bytes())
    out={}
    for mode,path in reset.OUT.items():
        out[mode]=challenge(mode,fitted["runs"][mode],json.loads(path.read_bytes()))
        print(mode,round(perf_counter()-t,2),flush=True)
    files=[*reset.OUT.values(),f.OUT,HERE/"write_challenge.py"]
    out["inputs"]={p.name:sha256(p.read_bytes()).hexdigest() for p in files}
    out["seconds"]=perf_counter()-t
    with OUT.open("x") as stream:
        print(json.dumps(out,separators=(",",":"),allow_nan=False),file=stream)


if __name__=="__main__":
    main()
