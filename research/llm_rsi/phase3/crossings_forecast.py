"""Public 27C prediction. No network instances, dithering trials or grades used."""
import json
from math import pi, sqrt

import numpy as np

from . import crossings as a


def surprise(rng,n,lam,tied_preferred,smooth,mu,p0,p1):
    """Limit of the scalar grade SIGN on a board panel under critical scaling."""
    k,m = a.t.K,a.t.M
    rate = 2*lam*k*mu/sqrt(pi)
    jumps = rng.poisson(rate,n)
    ix = np.repeat(np.arange(n),jumps)
    rare = rng.random(len(ix))<tied_preferred
    count = ((rng.random(len(ix))<np.where(rare,p1,p0)).astype(int)
             +(rng.random(len(ix))<p0))
    radial = rng.rayleigh(size=len(ix))
    tangent = rng.standard_normal(len(ix))
    value = count*radial/sqrt(2)+(count==1)*sqrt(.5-1/m)*tangent
    total = np.bincount(ix,value,minlength=n)
    scores = smooth+total/(2*lam*k)
    return dict(rate=rate,correct=float((scores>0).mean()),mean=float(scores.mean()))


def forecast():
    rng = np.random.default_rng(8221)
    mu = a.maximum(a.t.M)
    p0,p1 = a.low_rate(False),a.low_rate(True)
    n = 16384
    shape = n,a.t.K,a.t.M
    h,e = rng.standard_normal((2,*shape))
    y = a.C*h+sqrt(1-a.C**2)*e
    values = np.where(y.argmax(-1)==h.argmax(-1),p1,p0)
    smooth = float((values*(h.mean(-1)-h.max(-1))).mean())
    phi = a.other(h,np.zeros(shape,bool),e,y)[-1]
    genuine = float((p0-p1)*phi.mean())
    tied,_ = a.interventions(rng,n)
    true = (a.C*tied+sqrt(1-a.C**2)*rng.standard_normal(shape)).argmax(-1)
    first_two = float((true<2).mean())
    points = [surprise(rng,n,g*a.N,first_two,smooth,mu,p0,p1) for g in a.SIGMAS]
    return dict(key=8221,scalar=[a.poisson(a.RHO,x) for x in a.DELTA],
                boards=points,smooth=smooth,direct=genuine,
                grade=genuine*a.C/sqrt(1-a.C**2),mu=mu,p0=p0,p1=p1,
                active=smooth+mu*(p0-.5*(p0-p1)*first_two),
                passive=(p0-p1)*a.C*mu,top_pair=first_two,
                rare_upper=a.bound(a.N,a.SIGMAS[0]))


if __name__=="__main__":
    print(json.dumps(forecast(),indent=2,allow_nan=False))
