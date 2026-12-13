"""A public, one-pass test of grading one reset by an independent second one."""
import json
from time import perf_counter

import numpy as np

from . import twins as t
from .domain import HERE

KEY, COUNT = 8181, 48
OUTPUT = HERE/f"twin-check-{KEY}.json"
ROSTER = ("valid","hand","degree","reverse")


def degree(stream):
    """A signed reference using only links, source directions and descriptors."""
    a = np.zeros((t.D,t.D),np.float64)
    for inputs,_ in stream:
        excess = inputs.edges.sum(2)-(t.K-1)*t.M*t.P
        y = (excess[:,None]@inputs.field)[:,0]
        a += inputs.x.T@y
    return (a-a.T)/len(stream)/len(inputs.x)


def product(a,b):
    return (a.reshape(len(a),-1).astype(float)@b.reshape(len(b),-1).astype(float).T)/t.D


def side(key,j,name):
    stream = t.school(key,j,name)
    a,_,v = t.solve(t.ZERO,stream)
    b,_,h = t.solve(t.FIXED,stream)
    return np.stack([a,b,degree(stream),-b]),[v,h]


def audit(key):
    j = t.law(key)
    x,a = side(key,j,"first")
    y,b = side(key,j,"second")
    cross = product(x,y)
    return dict(cross=((cross+cross.T)/2).tolist(),
                within=((product(x,x)+product(y,y))/2).tolist(),
                exact=product(.5*(x+y),j[None])[:,0].tolist(),counts=[a,b])


def blind(rows):
    cov = np.mean([r["cross"] for r in rows],axis=0)
    energy = np.mean([r["within"] for r in rows],axis=0).diagonal()
    signs = np.sign(cov[:,2])
    scale = np.sqrt(cov.diagonal().clip(min=0))*signs
    return dict(quality=scale.tolist(),fraction=(scale**2/energy).tolist(),
                energy=energy.tolist(),cross=cov.tolist())


def compare(rows,est):
    truth = np.mean([r["exact"] for r in rows],axis=0)
    frac = truth**2/np.array(est["energy"])
    q = np.array(est["quality"])
    idx = [0,1,3]
    error = float(abs(q[idx]-truth[idx]).max())
    delta = float(abs(frac-est["fraction"])[idx].max())
    bias = float(est["energy"][0]-est["cross"][0][0])
    passed = (error<=.04 and delta<=.07 and q[0]>0 and q[3]<0
              and est["fraction"][1]>2*est["fraction"][0] and bias>=.15)
    return dict(direct=truth.tolist(),fraction=frac.tolist(),max_error=error,
                max_fraction_error=delta,optimism=bias,held=bool(passed))


def main():
    start = perf_counter()
    history = [audit((KEY,i)) for i in range(COUNT)]
    prediction = blind(history)
    comparison = compare(history,prediction)
    with OUTPUT.open("x") as dest:
        data = dict(key=KEY,roster=ROSTER,rows=history,blind=prediction,
                    audit=comparison,seconds=perf_counter()-start)
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=dest)
    print(prediction,comparison)


if __name__=="__main__":
    main()
