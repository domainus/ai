"""Grades for discontinuous teaching rules on independent scalar and board panels."""
from math import asin, comb, erf, exp, pi, sqrt

import numpy as np

from . import network, twins as t

C, RHO = .75,.55
N, BOARDS, SCALARS = 64,512,4096
SIZE = 2048
DELTA = (.125,1.,4.,16.)
SIGMAS = (2.**-16,2.**-10,2.**-6,.25)
LIMIT = 170


def maximum(m):
    # Integrate m(m-1) phi(t)^2 Phi(t)^(m-2).
    x,w = np.polynomial.legendre.leggauss(128)
    y = 9*x
    p = np.array([.5+.5*erf(z/sqrt(2)) for z in y])
    return float(9*m*(m-1)*(w@(np.exp(-y*y)*p**(m-2)))/(2*pi))


def low_rate(preferred):
    forced = (t.K-1)*int(preferred)
    n = t.M*(t.K-1)-forced
    return sum(comb(n,j)*t.P**j*(1-t.P)**(n-j) for j in range(LIMIT-forced+1))


def copy_variance(g):
    d = asin(g)
    sc = g*sqrt(1-g*g)
    return 1+2/pi*(sc-d+(1-g*g)/g**2*(sc+d))


def bound(n,g,m=t.M,k=t.K):
    per = min(1.,2*asin(g)*maximum(m)/sqrt(pi))
    return 1-(1-per)**(n*k)


def poisson(c,lam,bins=2048):
    """Round individual radii both ways, including the truncation tail."""
    if not (0<c<1 and 0<lam<=16):
        raise ValueError("grid range")
    rate = 2*lam/pi
    threshold = lam*(1-c)*sqrt(2/pi)
    x = np.linspace(0.,threshold,bins+1)
    mass = -np.diff(np.exp(-.5*x*x))
    floor = np.array([1.])
    w = exp(-rate)
    lower,upper = w,w
    for k in range(1,49):
        floor = np.convolve(floor,mass)[:bins]
        w *= rate/k
        # floor indices start at 0. The upper integer for a sum is floor + k.
        lower += w*floor[:max(0,bins-k+1)].sum()
        upper += w*floor.sum()
    return float(1-upper-1e-12),float(1-lower+1e-12)


def copying(h,z,g):
    a = sqrt(1-g*g)
    return np.where(a*abs(h)>g*abs(z),abs(h),-(a/g)*abs(z))


def interventions(rng,n):
    """Normal scores on the tie surface, options 0 and 1 tied for first."""
    out = np.empty((n*t.K,t.M))
    count,tries = 0,0
    while count<len(out):
        size = min(65536,(len(out)-count)*5)
        row = rng.standard_normal((size,t.M-1))
        idx = row.argmax(-1)
        top = row[np.arange(size),idx]
        row[np.arange(size),idx] = row[:,0]
        row[:,0] = top
        accept = rng.random(size)<np.exp(-.5*top**2)
        sel = row[accept][:len(out)-count]
        sel = np.column_stack((sel[:,0],sel))
        out[count:count+len(sel)] = sel
        count += len(sel)
        tries += len(row)
    return out.reshape(n,t.K,t.M),tries


def boards(rng,h):
    e = rng.standard_normal(h.shape)
    y = C*h+sqrt(1-C*C)*e
    masks = network.draw(rng,y.argmax(-1),t.M,t.P)
    size = np.bitwise_count(masks).sum(-1)
    return (size<=LIMIT),e,y


def gamma_pair(h,z,mask,g):
    """Abstain at a low-degree top option, compared to copying that option."""
    a = sqrt(1-g*g)
    x = h-h.mean(-1,keepdims=True)
    d = z-z.mean(-1,keepdims=True)
    def pick(sign):
        top = (a*h+sign*g*z).argmax(-1,keepdims=True)
        def take(row):
            return np.take_along_axis(row,top,axis=-1)[...,0]
        return top[...,0],take(mask*x),take(mask*d)
    i,p,u = pick(1.)
    j,q,v = pick(-1.)
    # Cancel the two noise terms before scaling, exact on unchanged choices.
    return .5*((u-v)*(a/g)-(p+q)),i!=j


def other(h,mask,e,y):
    i = h.argmax(-1,keepdims=True)
    def chosen(a):
        return np.take_along_axis(a,i,axis=-1)[...,0]
    refuse = chosen(mask)
    score = refuse*(h.mean(-1)-chosen(h))
    direct = refuse*(e.mean(-1)-chosen(e))
    passive = (mask*(h.mean(-1,keepdims=True)-h)).sum(-1)
    best = np.partition(y,-2,axis=-1)[...,-2:]
    rival = np.where(y.argmax(-1)==i[...,0],best[...,0],best[...,1])
    margin = (rival-C*chosen(h))/sqrt(1-C*C)
    return score,direct,passive,np.exp(-.5*margin**2)/sqrt(2*pi)
