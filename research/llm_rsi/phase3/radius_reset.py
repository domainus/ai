"""Erase solver state and hand over only an unsigned edit scale at 42B."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import radius as r, radius_fit as fit, xor as x, xor_search
from .domain import HERE,seed

RESETS=6


def demonstration(key):
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    a,history=x.tight(key,8,32,512,True)
    features=[]
    masks=[]
    for op in history.T:
        _,moves,f=x.inspect(a,True)
        features.append(f)
        masks.append(moves==1)
        x.step(a,op)
    f,m,y=np.concatenate(features),np.concatenate(masks),history.T.ravel()
    ids=np.arange(len(m))
    if not m[ids,y].all():
        raise ArithmeticError("unreachable demonstration")

    def loss(w):
        z=f@w
        z[~m]=-np.inf
        val=(logsumexp(z,axis=1)-z[ids,y]).sum()
        g=softmax(z,axis=1)
        g[ids,y]-=1
        return val+.5*(w@w),np.einsum("ij,ijk->k",g,f)+w

    result=minimize(loss,x.rule(),jac=True,method="L-BFGS-B")
    if not result.success:
        raise ArithmeticError(result.message)
    return 3*result.x+r.START


def restart(key,item,pool,spot):
    basis=np.array(item["basis"])
    names=list(item["rules"])+list(item["direct"])
    radii=np.array([item["rules"].get(n,np.zeros(r.PROGRAMS)) for n in names])
    initial=np.array([item["direct"].get(n,np.zeros(r.PROGRAMS)) for n in names])
    actors=[]
    trials=[]
    for i in range(RESETS):
        school=r.School(seed(key,"reset",i),basis,pool,spot)
        c,_,work=school.train(radii,initial)
        actors.append(c)
        trials.append(work.tolist())
    return dict(names=names,coefficients=np.stack(actors,1).tolist(),fit=trials)


def run(mode):
    key=fit.MODES[mode]+1
    src=HERE/f"radius-fit-{key-1}.json"
    out=HERE/f"radius-reset-{key}.json"
    if out.exists():
        raise FileExistsError(out)
    clock=perf_counter()
    original=json.loads(src.read_bytes())
    if original["mode"]!=mode or any(sha256((HERE/k).read_bytes()).hexdigest()!=v
                                     for k,v in original["hashes"].items()):
        raise ValueError("run inputs changed")
    xor_search.functions()
    with ThreadPoolExecutor(9) as pool:
        actors={role:restart(key,item,pool,mode=="spot") for role,item in original["banks"].items()}
    result=dict(key=key,mode=mode,resets=RESETS,actors=actors,demo=demonstration(key).tolist(),
                source=sha256(src.read_bytes()).hexdigest(),seconds=perf_counter()-clock)
    with out.open("x") as f:
        print(json.dumps(result,allow_nan=False,separators=(",",":")),file=f)
    print("fresh pupils",tuple(actors),len(actors["first"]["names"]),result["seconds"])


if __name__=="__main__":
    import sys
    run(sys.argv[1])
