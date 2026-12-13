"""Independent public challenge of the panel error law and its effect on planning."""

from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import breed_contrast as fit, breed_reset as check, breed_sql as sql
from . import panel_certificate as cert, panel_design as pd, panel_noise as law
from .domain import HERE, seed

KEY=9041
OUT=HERE/f"panel-{KEY}.json"
RANGE=tuple(range(2,10))
COUNT,TRIES=24,16
TRIALS=69
ARMS=dict(random_exact=(-1,"exact"), frame_exact=(0,"exact"),
          random_raw=(-1,"raw"),frame_raw=(0,"raw"),balanced=(0,"balanced"),
          shared=(0,"shared"), one=(1,"locked"),two=(2,"locked"),six=(6,"locked"),
          fresh=(0,"fresh"))


def sample(key,k,count=COUNT,tries=TRIES):
    s=sql.shop(key,48,k,20,count*tries)
    s=replace(s,practice=s.practice[:count].repeat(tries,0),client=s.client[:count].repeat(tries,0))
    rng=np.random.default_rng(seed(key,"policies"))
    private=sql.mask(rng.integers(0,2,(count,48),dtype=np.uint8)).repeat(tries)
    fallback=sql.mask(rng.integers(0,2,(count*tries,48),dtype=np.uint8))
    return s,private,fallback


def run(s,hidden,defaults,k,key,count,method):
    t=perf_counter()
    x,h=pd.design(seed(key,"order"),len(hidden),s.n,s.cost,TRIALS,count,9040)
    if not (x.sum(2)==s.cost).all():
        raise ArithmeticError("test cost")
    predicted=law.predict(method,k,s.practice[::TRIES])
    ref=pd.reward(x,s.practice,None)
    tape=None if method=="exact" else pd.guesses(seed(key,"offset"),method,s,x,h)
    y=pd.reward(x,s.practice,tape)
    answer=sql.choose(fit.predict(x,y)[1],s.cost)
    if not (np.bitwise_count(answer)==20).all():
        raise ArithmeticError("schedule")
    # One final ordinary eight-guess check, independent of training and withheld from fit.
    judge=None if method=="exact" else s.test_errors
    practice=sql.rate(answer[None,:,None],s.practice,judge).mean()
    rem=s.client&~answer[:,None]
    outcome=(rem&(hidden^defaults)[:,None])==0
    if (~outcome&(rem==0)).any():
        raise AssertionError("broken certificate")
    prob=np.ldexp(1.,-np.bitwise_count(rem).astype(np.int16))
    i=seed(key,method,count)
    b,j=i%len(s.start),(i//len(s.start))%32
    if outcome[b,j]!=check.execute(s,answer[b],hidden[b],defaults[b],s.client[b,j],i):
        raise AssertionError("SQLite disagreement")
    hits=outcome.reshape(-1,TRIES,32).sum(1)
    return dict(hits="".join("0123456789abcdefg"[v] for v in hits.flat),
                practice=float(practice),forecast=float(prob.mean()),certified=float((rem==0).mean()),
                mse=float(((y-ref)**2).mean()),predicted=predicted,seconds=perf_counter()-t)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    t=perf_counter()
    ranks=cert.ranks()
    scores={name:[] for name in ARMS}
    for k in RANGE:
        key=seed(KEY,"encounter",k)
        s,h,d=sample(key,k)
        for name,(count,method) in ARMS.items():
            scores[name].append(run(s,h,d,k,key,count,method))
        print(k,round(perf_counter()-t,2),flush=True)
    paths=("panel_trial","panel_certificate","panel_noise","panel_design","breed_contrast",
           "breed_sql","breed_reset","tutor_effect","reporting","domain")
    hashes={p+".py":sha256((HERE/(p+".py")).read_bytes()).hexdigest() for p in paths}
    data=dict(key=KEY,counts=[COUNT,TRIES,TRIALS],ladder=RANGE,ranks=ranks,scores=scores,
              hashes=hashes,seconds=perf_counter()-t)
    with OUT.open("x") as f:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    main()
