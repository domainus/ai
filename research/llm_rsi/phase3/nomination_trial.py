"""New public Gaussian descriptors and bit matrices. Report censored and full decoders."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import nomination as law, nomination_forecast as f
from .domain import HERE, seed

KEY = 8322
OUT = HERE/f"nominated-{KEY}.json"
P,N,K,M,D = law.P,law.N,law.K,law.M,law.D
ARMS = ("census","flat","nominee","half","calibrated")


def table(rng,directions,reps):
    """Truth and nomination share raw Gaussian descriptors, no scalar projection shortcut."""
    features = rng.standard_normal((reps,N,D,directions.shape[-1]))
    labels = (features@directions.T).argmax(-2)
    target = rng.integers(M,size=(reps,K))
    graph = rng.random((reps,K,M,N,D))<P
    i,j,k = np.ogrid[:reps,:K,:N]
    graph[i,j,target[:,:,None],k,labels[:,None,:,0]] = True
    return graph,labels[:,:,0],target,labels[:,:,1:]


def likelihood(count,selected,h):
    """Log likelihood up to constants common to all options at one site."""
    mass = (count-selected)*((1-h)/(D-1))+selected*h
    with np.errstate(divide="ignore"):
        return np.log(mass).sum(-1)


def answer(score,ties):
    best = score==score.max(-1,keepdims=True)
    return np.where(best,ties,-1.).argmax(-1)


def classify(graph,nominees,h,ties):
    counts = graph.sum(-1,dtype=np.int16)
    census = counts.sum(-1)
    with np.errstate(divide="ignore"):
        flat = np.log(counts.astype(float)).sum(-1)
    rows = [[answer(census,ties),answer(flat,ties)]]
    for j,reliability in enumerate(h):
        index = nominees[:,None,None,:,j,None]
        selected = np.take_along_axis(graph,index,axis=-1)[...,0]
        scores = [selected.sum(-1),likelihood(counts,selected,.5),
                  likelihood(counts,selected,reliability)]
        rows.append([answer(v,ties) for v in scores])
    return np.stack(sum(rows,[]),-1)


def test(blob):
    start = perf_counter()
    record = json.loads(blob)
    if (record["key"]!=f.KEY or tuple(record["names"])!=f.NAMES or
            record["fit"]!=sha256(f.f.OUT.read_bytes()).hexdigest()):
        raise ValueError("forecast binding")
    rng = np.random.default_rng(seed(KEY,"teacher"))
    h = np.asarray(record["predictions"])[:,:,0]
    labels = list(ARMS[:2])+[k+"."+a for k in f.NAMES for a in ARMS[2:]]
    exposures,solved = [],[]
    for dirs,est in zip(record["directions"],h,strict=True):
        graph,truth,word,nominees = table(rng,np.asarray(dirs),f.REPS)
        ties = rng.random((f.REPS,K,M))
        proposed = classify(graph,nominees,est,ties)
        success = (proposed==word[:,:,None]).sum(1)
        exposures.append((nominees==truth[:,:,None]).sum((0,1)).tolist())
        solved.append([np.bincount(s,minlength=K+1).tolist() for s in success.T])
    tally = np.asarray(solved).sum(0)
    means = np.stack([tally@np.arange(K+1)/K,tally[:,-1]],1)/tally[0].sum()
    summary = dict(zip(labels,means.tolist(),strict=True))
    refs = np.mean(exposures,axis=0)/(N*f.REPS)
    differences = {}
    for i,k in enumerate(f.NAMES):
        y = summary[k+".nominee"]
        differences[k] = (np.array([refs[i],*y])-record["means"][k][:3]).tolist()
    a = record["nominations"]["census"]
    differences["census"] = (means[0]-[a,a**K]).tolist()
    error = max(float(np.max(np.abs(v))) for v in differences.values())
    return dict(key=KEY,forecast=sha256(blob).hexdigest(),labels=labels,exposures=exposures,
                solved=solved,summary=summary,differences=differences,max_error=error,
                in_band=bool(error<=record["radius"]),seconds=perf_counter()-start)


if __name__=="__main__":
    result = test(f.OUT.read_bytes())
    with OUT.open("x") as dst:
        print(json.dumps(result,separators=(",",":"),allow_nan=False),file=dst)
    print(result["summary"],result["max_error"],result["in_band"],result["seconds"])
