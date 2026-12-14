"""Public exhaustive check of fixed and adaptive stage recovery."""

from hashlib import sha256
import json
from math import comb
from random import Random

from . import stream_identify as si
from . import stream_trigger as t
from .domain import HERE,seed

KEY=9282
OUT=HERE/f"stream-identify-{KEY}.json"


class Meter:
    def __init__(self,code):
        self.code=code
        self.resets=self.commands=0

    def __call__(self,w):
        self.resets+=1
        self.commands+=len(w)
        visible=t.execute([self.code],w)
        return tuple(z>>j&1 for j,z in enumerate(visible[x] for x in w))


def census(k):
    plans={"fixed":si.identify,"adaptive":lambda n,f:si.identify(n,f,adaptive=True),
           "two_batches":si.two_batches}
    for mode in ("bounded","retry"):
        rng=Random(seed(KEY,k,mode))
        plans[mode]=lambda n,f,rng=rng,b=mode=="bounded":si.private(n,f,rng,bounded=b)
    sums={name:dict(commands=0,resets=0,peak_commands=0,peak_resets=0)
          for name in plans}
    count=0
    for code in si.legal(k):
        count+=1
        for name,method in plans.items():
            ask=Meter(code)
            if method(k,ask)!=code:
                raise ArithmeticError((name,k,code))
            cost=sums[name]
            for f in ("commands","resets"):
                value=getattr(ask,f)
                cost[f]+=value
                cost["peak_"+f]=max(cost["peak_"+f],value)
    if count!=9**k-2*8**k+7**k or sums["bounded"]["peak_resets"]>3:
        raise ArithmeticError("census")
    fixed=1 if k==2 else 9 if k==3 else 3*comb(k,2)+k-1
    if sums["fixed"]["commands"]!=fixed*count:
        raise ArithmeticError("fixed cost")
    return dict(k=k,codes=count,totals=sums)


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    files=["domain.py","stream_peel.py","stream_trigger.py","stream_identify.py",
           "stream_identify_check.py"]
    record={"public_key":KEY,"sources":{x:sha256((HERE/x).read_bytes()).hexdigest()
                                         for x in files},"rows":[]}
    for k in range(2,7):
        row=census(k)
        print(row,flush=True)
        record["rows"].append(row)
    data=json.dumps(record,sort_keys=True,indent=2,allow_nan=False)
    with OUT.open("x") as f:
        print(data,file=f)
