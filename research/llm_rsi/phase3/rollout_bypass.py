"""Post hoc probes on the spent 8002 key. Never used to select a program."""
from itertools import product
import json
from time import perf_counter

import numpy as np

from . import clinic, rollout_learn as learn
from .clinic_screen import evaluate
from .domain import HERE


def search(masks, limit):
    """First feasible clique, min-domain site, original option order, forward checks."""
    n, k = masks.shape
    m = n//k
    if n!=m*k or not 0<m<=64 or limit<1:
        raise ValueError("bad search size")
    steps = 0
    path = [-1]*k

    def visit(available):
        nonlocal steps
        if not available:
            return True
        j = min(available,key=lambda s:available[s].bit_count())
        options = available[j]
        while options and steps<limit:
            i = (options&-options).bit_length()-1
            options ^= 1<<i
            steps += 1
            path[j] = i
            rem = {s:a&int(masks[j*m+i,s]) for s,a in available.items() if s!=j}
            if all(rem.values()) and visit(rem):
                return True
        return False

    found = visit(dict.fromkeys(range(k),(1<<m)-1))
    return (path if found else None),steps


def recover(boards, limit):
    n,l,k,m,d = boards.fields.shape
    if m!=16:
        raise ValueError("expected 16 options")
    masks = np.packbits(boards.links,axis=-1,bitorder="little").view("<u2").reshape(-1,k*m,k)
    picks = np.zeros((n,l,k),np.int16)
    attempts = []
    for i,case in enumerate(masks):
        path,count = search(case,limit)
        if path is None:
            raise ValueError("incomplete calibration")
        picks[i//l,i%l] = path
        attempts.append(count)
    if not clinic.verify(boards,picks[:,:,None,:]).all():
        raise ArithmeticError("infeasible witness")
    chosen = np.take_along_axis(boards.fields,picks[...,None,None],axis=3).squeeze(3)
    vectors = chosen-boards.fields.mean(3)
    w = clinic.unit(vectors.reshape(n,l*k,d).mean(1))
    return w,picks,attempts


def subsets(key,history):
    """Evaluate every subset of the six two-slot changes in Blind round three."""
    panel = learn.panels(key,("jury",3))
    start = learn.programs(history)[2]
    full = tuple(map(tuple,history[2]["proposal"]))
    ref = learn.reference(panel,start,"blind")
    data = {}
    for bits in product("01",repeat=6):
        p = tuple((a,b)[int(bit)] for a,b,bit in zip(start,full,bits,strict=True))
        v = panel[0].apply(p)
        data["".join(bits)] = [float(learn.alignment(v,t).mean()) for t in (ref,panel[2])]
    return data


def main():
    clock = perf_counter()
    key = 8002
    record = json.loads((HERE/f"rollout-programs-{key}.json").read_bytes())
    results = subsets(key,record["history"]["blind"]["self"])
    u = clinic.labs((key,"reset"),learn.LABS,learn.DIM)
    boards = clinic.generate((key,"reset-fit"),u,*learn.TRAIN)
    start = perf_counter()
    w,picks,attempts = recover(boards,20000)
    fit_time = perf_counter()-start
    labels = np.einsum("ntjmd,nd->ntjm",boards.fields,u).argmax(-1)
    client = evaluate(key,u,{"search":(w,"gap")})["search"]
    output = dict(public=key,subsets=results,visits=attempts,picks=picks.tolist(),
                  preferences=int((picks==labels).sum()),fit_seconds=fit_time,
                  seconds=perf_counter()-clock,alignment=float(learn.alignment(w,u).mean()),
                  reset=client)
    with (HERE/f"rollout-bypass-{key}.json").open("x") as fd:
        json.dump(output,fd,allow_nan=False,separators=(",",":"))
        fd.write("\n")
    print(max(attempts),sum(attempts),output["preferences"],fit_time,client["hits"],client["pooled"])


if __name__=="__main__":
    main()
