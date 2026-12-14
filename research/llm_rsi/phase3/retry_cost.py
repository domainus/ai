"""Exact finite trial counts for the two-population retry example."""

from fractions import Fraction as Q
from functools import lru_cache
from math import comb, e, exp


@lru_cache(1024)
def hard(k,b):
    if type(k) is not int or type(b) is not int or not 2<=k<b:
        raise ValueError("require 2<=k<b")
    m0=b-k+1
    cost=second=0
    for j in range(b+1):
        count=comb(b,j)*(k-1)**(b-j)
        cost+=count*(b if j<m0 else Q(m0*(b+1),j+1))
        second+=count*(j*comb(b-j,k))**2
    norm=(b-k)*comb(b,k)
    return Q(cost,k**b),Q(second*k*k,k**b*norm**2)


def optimum(k,x):
    """Exact minimizer for a fixed common horizon with second-or-later hit exit."""
    if type(k) is not int or not 2<=k or not 0<x<1:
        raise ValueError("k>=2 and an interior mixture")
    x=Q(x)
    mean2=Q(k-1,k)**(2*k)
    best=None
    b=k+1
    while True:
        easy=b-k+1
        if best and easy*x*(1-x)*mean2>best[0]:
            return best[1],best[0]
        cost,m2=hard(k,b)
        loss=(x*cost+(1-x)*easy)*x*(m2-x*mean2)
        if not best or loss<best[0]:
            best=(loss,b)
        b+=1


def gap(x):
    """Sign and optimizer for the bulk branch, .5<=x<1."""
    if not .5<=x<1:
        raise ValueError("bracket")
    lo,hi=0.,1.
    for _ in range(54):
        a=.5*(lo+hi)
        r=exp(a)*(1-a+a*a)
        h=a*a*(1-(1-x)*a)*(1+a)*exp(a)-r+x
        if h<0:
            lo=a
        else:
            hi=a
    return (1/a-1+x)*(r-x)-x*(2-3/e)*(e-x),1/a


def boundary():
    lo,hi=.5,.52
    for _ in range(44):
        x=.5*(lo+hi)
        difference,ratio=gap(x)
        if difference>0:
            lo=x
        else:
            hi=x
    return x,ratio


if __name__=="__main__":
    print("threshold and competing horizon ratio",boundary())
    for k in (4,16,64):
        print(k,[optimum(k,Q(j,20))[0] for j in (4,7,10,11,14,16)])
