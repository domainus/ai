"""Public 35B. The teacher disappears after one budget of certified lessons."""

from base64 import b85encode,b85decode
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter
from types import SimpleNamespace
from zlib import compress,decompress

import numpy as np

from . import breed_reset as db, breed_sql as s, peel_fit as f, peel_audit
from .domain import HERE,seed

KEY=9074
LADDER=tuple(range(3,11))
DAYS,PER,TRIES=8,16,16
ROLES=("direct","recipient")
OUT={mode:HERE/f"peel-{mode}-{KEY}.json" for mode in f.MODES}


def pack(x):
    return b85encode(compress(x.astype(np.uint8).tobytes(),9)).decode()


def unpack(text):
    raw=np.frombuffer(decompress(b85decode(text)),np.uint8).reshape(PER,len(LADDER),32)
    if raw.max()>TRIES:
        raise ValueError("hit count")
    return raw


def teach(teacher,donor,fresh,lab,key,mode):
    lesson,_=f.net.lessons(teacher,donor,lab,mode)
    student=f.net.start(seed(key,"init"))
    x=lesson.transcript.inputs(fresh)
    f.net.update(student,lesson,x,seed(key,"update"))
    if ((s.mask(lesson.target)^lab.policy)&s.mask(lesson.count>0)).any():
        raise ArithmeticError("wrong label")
    proof={k:v for k,v in lesson.audit.items() if k!="first"}
    proof["student"]=f.net.digest(*[v.numpy() for v in student[0].state_dict().values()])
    return f.net.Agent(student[0]),proof


def solve(policy,book,bank,mode,key):
    words=[]
    for i in range(0,len(bank.policy),256):
        piece=slice(i,i+256)
        tape=f.net.r.Tape(bank.tape.initial[piece],bank.tape.noise[piece])
        practice=f.sql.Workshop(bank.practice[piece],None,bank.policy[piece],tape)
        _,_,answer,_=f.net.collect(policy,book,tape,lambda x:practice.score(x,mode))
        words.append(answer)
    word=s.mask(np.concatenate(words))
    hits=(((word^bank.policy)[:,None])&bank.clients)==0
    i,j=key%len(word),key//len(word)%32
    ok=db.execute(SimpleNamespace(n=64),np.uint64(0),bank.policy[i],word[i],bank.clients[i,j],key)
    if ok!=hits[i,j]:
        raise ArithmeticError("SQLite mismatch")
    trials=hits.reshape(PER,len(LADDER),TRIES,32).sum(2)
    err=(word^bank.policy)[:,None]&bank.practice
    return dict(hits=pack(trials),practice=int((err==0).sum()),word=f.net.digest(word),
                feedback=float(np.ldexp(1.,-np.bitwise_count(err).astype(np.int16)).mean())
                if mode=="strong" else float((err==0).mean()))


def day(mode,i):
    begin=perf_counter()
    f.net.deterministic()
    models=f.load(mode,json.loads(f.OUT.read_bytes()))
    key=seed(KEY,"reset",i)
    lab=f.sql.school(seed(key,"teach"),56,f.FIT)
    exam=f.sql.school(seed(key,"solve"),64,LADDER*PER,TRIES)
    order=np.random.default_rng(seed(key,"book")).permutation(64)
    donor=f.net.r.load("live")
    fresh=f.net.r.load("recipient")[order]
    data={}
    for name,teacher in models.items():
        start=perf_counter()
        pupil,proof=teach(teacher,donor,fresh,lab,key,mode)
        elapsed=perf_counter()-start
        direct=solve(teacher,donor,exam,mode,seed(key,"direct",name))
        wall=perf_counter()-start-elapsed
        transfer=solve(pupil,fresh,exam,mode,seed(key,"recipient",name))
        data[name]=dict(direct=direct,recipient=transfer,teaching=proof,
                        seconds=[elapsed,wall,perf_counter()-start-elapsed-wall])
    return dict(index=i,order=order.tolist(),scores=data,seconds=perf_counter()-begin)


def main():
    f.net.deterministic()
    if any(p.exists() for p in OUT.values()):
        raise FileExistsError("occupied")
    peel_audit.audit(json.loads(f.OUT.read_bytes()))
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in
            (f.OUT,HERE/"peel_reset.py",HERE/"peel_read.py",HERE/"peel_audit.py",
             HERE/"breed_reset.py",HERE/"reporting.py",HERE/"breed_gate.py")}
    with ProcessPoolExecutor(max_workers=3) as workers:
        for mode in f.MODES:
            t=perf_counter()
            futures=[workers.submit(day,mode,i) for i in range(DAYS)]
            records=[]
            for fut in futures:
                records.append(fut.result())
                print(mode,len(records),round(perf_counter()-t,2),flush=True)
            raw=dict(records=records,mode=mode,key=KEY,seconds=perf_counter()-t,hashes=hashes)
            with OUT[mode].open("x") as fd:
                print(json.dumps(raw,separators=(",",":"),allow_nan=False),file=fd)


if __name__=="__main__":
    main()
