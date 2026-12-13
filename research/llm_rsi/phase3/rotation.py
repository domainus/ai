"""Public proposals graded on residual information in one Gaussian score channel."""
from math import erf, sqrt
import numpy as np

from . import network, twins as t

HAND, MODEL, HOT = t.BASIC, "D3D8C5F4", "H4"*4
# left, right, student cosine
PAIRS = ((HAND,MODEL,.2),(MODEL,HAND,.65),(MODEL,HOT,.65),(HOT,MODEL,.9))
TARGETS = (.625,.80,.95)
N, BATCH = 640, 16


def frontier(c,r):
    if not 0<=r<=c<=1 or r==1:
        raise ValueError("unattainable or degenerate pair")
    return sqrt((c*c-r*r)/(1-r*r))


def rotate(h,z,c,r):
    frontier(c,r)
    a = r/c if c else 1.
    b = sqrt(1-a*a)
    return a*h+b*z,b*h-a*z


def strength(y,x,r):
    if not 0<=r<1:
        raise ValueError("degenerate residual")
    return (y-r*x)/sqrt(1-r*r)


def message(x,links,code):
    """Coefficients of the centered descriptor sum, without reading the descriptors."""
    pairs = t.parse(code)
    q = t.soft(pairs[0][0]*x)
    for b,g in pairs:
        votes = (links@q.reshape(len(x),-1,1)).reshape(x.shape)
        q = t.soft(b*x+(g/t.P)*votes)
    return t.direction((q-t.soft(b*x)).reshape(len(x),-1))


def graph(rng,y):
    words = y.argmax(-1)
    mask = network.draw(rng,words,t.M,t.P)
    a = (mask[...,None]>>np.arange(t.M,dtype=np.uint64))&1
    return a.reshape(len(y),t.K*t.M,t.K*t.M).astype(np.float32)


def probability(margins,c,r):
    """Agreement with the exact finite sample on this same pair of updates."""
    frontier(c,r)
    if c==1:
        return np.ones_like(margins)
    k = sqrt((c*c-r*r)/(2*(1-c*c)))
    return np.array([.5+.5*erf(k*abs(z)) for z in margins])


def cutoff(margins,r,target):
    margins = np.asarray(margins)
    if not (margins.ndim==1 and margins.size and .5<target<1
            and np.isfinite(margins).all() and np.all(margins!=0)):
        raise ValueError("non-invertible calibration")
    lo,hi = r,1.
    for _ in range(50):
        mid = (lo+hi)/2
        if probability(margins,mid,r).mean()>=target:
            hi = mid
        else:
            lo = mid
    if abs(probability(margins,hi,r).mean()-target)>1e-8:
        raise ArithmeticError("boundary too sharp")
    return hi


def sample(rng,pair,n,c=None):
    """Calibration draws X,E directly. Test draws a teacher, then performs the split."""
    left,right,r = pair
    out = []
    for i in range(0,n,4):
        m = min(4,n-i)
        shape = (m*BATCH,t.K,t.M)
        if c is None:
            x,e = rng.standard_normal((2,*shape))
            y = r*x+sqrt(1-r*r)*e
        else:
            y,u,z = rng.standard_normal((3,*shape))
            h = c*y+sqrt(1-c*c)*u
            x,w = rotate(h,z,c,r)
            e = strength(y,x,r)
        links = graph(rng,y)
        xf = x.astype(np.float32)
        delta = (message(xf,links,left)-message(xf,links,right)).reshape(m,-1).astype(float)
        norm = np.linalg.norm(delta,axis=1)
        if (norm==0).any():
            raise ArithmeticError("tied rules")
        def grade(z):
            return np.sum(delta*z.reshape(m,-1),axis=1)/norm
        exact = grade(e)
        if c is None:
            out.append(exact)
        else:
            out.append(np.stack([exact,grade(w)],axis=1))
    return np.concatenate(out)
