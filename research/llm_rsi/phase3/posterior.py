"""Upper bounds for hidden path accuracy, conditioned on the observed error histograms."""
from math import exp, fsum, log, log1p

import numpy as np

BETS = (.05,.1,.2,.35,.5,.75,.95)
SCALE = 10**7


def census(kinds,residuals,types=8):
    if ((kinds<0).any() or (kinds>=types).any() or kinds.shape!=residuals.shape
            or residuals.dtype.kind!="i" or (residuals< -1).any()):
        raise ValueError("bad residual array")
    output = []
    for kind in range(types):
        values = residuals[kinds==kind]
        errors = np.unique(values[values>0],return_counts=True)[1]
        output.append([int((values>=0).sum()),int((values==0).sum()),int(errors.max(initial=0))])
    return output


def bounds(graph,valid,summary,steps=10):
    """Walk relaxation. The probability recursion only has to cover simple paths."""
    n,e = graph.kind.shape
    tally = np.asarray(summary)
    if (tally.shape!=(8,3) or n*e>10**9 or (tally<0).any() or (tally>n*e).any()
            or not np.issubdtype(tally.dtype,np.integer)
            or (tally[:,1:].sum(1)>tally[:,0]).any() or not 1<=steps<=100
            or valid.dtype!=bool or valid.shape!=(n,e)):
        raise ValueError("bound shape")
    count,zero,atom = tally.astype(np.int64).T
    if not np.array_equal(np.bincount(graph.kind[valid],minlength=8),count):
        raise ValueError("census mismatch")
    rows = np.arange(n)[:,None]
    a,b = graph.endpoints.transpose(2,0,1)
    previous = np.full((n,graph.nodes),-1,np.int64)
    previous[:,0] = SCALE
    for t in range(steps):
        denom = np.maximum(count-t,1)
        h = np.where(count<=t,denom,np.minimum(denom,atom))[graph.kind]
        if not t:
            h.fill(0)  # zero residual before the first edge
        r = np.maximum(h,np.minimum(denom,zero)[graph.kind])
        d = denom[graph.kind]
        current = previous.copy()
        for u,v in ((a,b),(b,a)):
            q = previous[rows,u]
            value = np.where(valid&(q>=0),(SCALE*h+(r-h)*q+d-1)//d,-1)
            np.maximum.at(current,(rows,v),value)
        previous = current
    return np.maximum(0,previous[:,1:graph.goals+1])


def log_lower(score,p,b,margin=0.):
    """Minimize expected log factor at six upper marginal bounds, without independence."""
    if (len(p)!=6 or not 0<=score<=6 or not 0<b<1 or not 0<=margin<=6 or
            any(not 0<=x<=1 for x in p)):
        raise ValueError("factor")
    q = sorted(p,reverse=True)
    f = [log1p(b*(score-i-margin)/(6+margin)) for i in range(7)]
    return f[0]+fsum((f[i+1]-f[i])*u for i,u in enumerate(q))


def evidence(actual,upper,margin=0.):
    if len(actual)!=len(upper):
        raise ValueError("panels differ")
    logs = [fsum(log_lower(v,p,b,margin) for v,p in zip(actual,upper,strict=True))
            for b in BETS]
    return max(logs)+log(fsum(exp(x-max(logs)) for x in logs)/len(logs))
