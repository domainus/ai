"""Public feasibility of detecting and deploying one more pooling instruction."""

import json
from time import perf_counter

import numpy as np

from . import curator as c, symmetry as s
from .domain import HERE

KEY = 8821
OUT = HERE/f"symmetry-headroom-{KEY}.json"


def signed(program):
    a = s.apply(program,(s.INDEX==0).astype(float))
    return np.sign(a).astype(int)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    truth = s.planted(KEY)
    sig = signed(truth)
    rows = []
    for n in (6,12):
        for i in range(16):
            data = s.school((KEY,n,i),truth,n)
            for rank in range(7):
                program = truth[:rank]
                tape, lesson, info = data.complete(program)
                u = s.train(program,tape)
                row = dict(n=n, i=i, rank=rank, initial=data.initial, second=info,
                           w=float(data.law@u/s.P))
                if rank<6:
                    obs = s.evidence(data.first,lesson)
                    for name,writer in (("static",()),("live",program)):
                        options,hints = s.proposals(program,writer,obs,obs)
                        row[name] = dict(hits=int(sum(sig[options]!=0)),
                            correct=[int(sig[d] and sig[d]==np.sign(v[1]))
                                     for d,v in zip(options,hints,strict=True)])
                rows.append(row)
        for k in range(7):
            part = [r for r in rows if r["rank"]==k and r["n"]==n]
            score = np.mean([r["w"] for r in part])
            second = sum(r["second"]["count"] for r in part)
            print(n,k,round(score,3),second,[(sum(r[a]["hits"] for r in part),
                sum(any(r[a]["correct"][:4]) for r in part)) for a in ("static","live") if k<6])
    with OUT.open("x") as f:
        print(json.dumps(dict(key=KEY, truth=truth, rows=rows, seconds=perf_counter()-start),
              allow_nan=False,separators=(",",":")),file=f)


if __name__ == "__main__":
    main()
