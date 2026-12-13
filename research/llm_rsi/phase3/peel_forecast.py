"""Condition on frozen neural errors. No scoring panels are made here."""

from functools import lru_cache
from hashlib import sha256
import json
from math import comb

import numpy as np

from . import peel, peel_fit as f, breed_sql as s
from .domain import HERE

N,K,M=64,8,32
B=256
KEY=9072
OUT=HERE/f"peel-forecast-{KEY}.json"
BASE=comb(comb(N,K),M)


def flags():
    """The analyst alone can align returned words and errors after the solve."""
    bank=f.sql.school(KEY,N,(K,)*B)
    data=json.loads(f.OUT.read_bytes())
    models=f.load("blind",data)
    book=f.net.r.load("live")
    for who in ("g0","g6"):
        trace,_,word,z=f.net.collect(models[who],book,bank.tape,lambda x:bank.score(x,"blind"))
        truth=bank.policy[:,None]&s.bits(N)!=0
        err=word^truth
        order=np.argsort(abs(z),axis=1,kind="stable")
        for direction,idx in (("low",order),("high",order[:,::-1])):
            yield who+"_"+direction,np.take_along_axis(err,idx,1),dict(
                trace=f.net.digest(trace.entry,trace.queries,trace.rewards,word,z),order=f.net.digest(idx))
    for e in (20,23,24,28):
        yield str(e),np.arange(N)[None,:]<e,{}


@lru_cache(None)
def counts(e):
    return peel.once(N,K,M,e),peel.terminal(N,K,M,e)


def expect(errors):
    clients=covered=remaining=0
    for row in errors:
        clients+=row.unseen
        remaining+=sum(i*n for i,n in enumerate(row.residual))
        covered+=row.covered
    return dict(client=clients/((comb(N,K)-M)*BASE*len(errors)),
                labels=covered/(N*BASE*len(errors)),remaining=remaining/(N*BASE*len(errors)))


def forecast(rows):
    first=[]
    terminal=[]
    for flags in rows:
        a,b=counts(int(flags.sum()))
        first.append(peel.Counts(a.residual,a.covered(flags),a.unseen))
        terminal.append(b)
    return dict(start=float(rows.sum(1).mean()),once=expect(first),closure=expect(terminal),
                flags=[f"{v:016x}" for v in s.mask(rows)])


def main():
    f.net.deterministic()
    rows={}
    for name,errors,log in flags():
        rows[name]=dict(log,**forecast(errors))
        print(name,rows[name]["start"],rows[name]["once"],rows[name]["closure"],flush=True)
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in (f.OUT,HERE/"peel_forecast.py")}
    with OUT.open("x") as stream:
        print(json.dumps(dict(rows=rows,key=KEY,hashes=hashes),allow_nan=False,
                         separators=(",",":")),file=stream)


if __name__=="__main__":
    main()
