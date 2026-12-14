"""Exact public portfolio values and a rational upper bound for any fixed mixture."""

from fractions import Fraction as Q
from math import comb

import numpy as np

R=(1,4,16)
GRID=1<<28


def population(tab):
    m=comb(tab.n,2)
    return [Q(int(c),4*comb(m,int(k))) if k>=3 else Q(0)
            for c,k in zip(tab.size,tab.rungs())]


def propose(tab,portfolio):
    """Move mass from the least useful active tree to the most useful one."""
    x=np.zeros(len(portfolio))
    x[0]=1
    h=portfolio/tab.size
    a=np.array(population(tab),float)
    def price(y):
        z=1-y@h
        return h@(a*(1+4*z**3+16*z**15)/3)
    for _ in range(2048):
        g=price(x)
        i=g.argmax()
        j=np.where(x>0,g,np.inf).argmin()
        if g[i]-g[j]<1e-12:
            break
        d=np.eye(len(x))[i]-np.eye(len(x))[j]
        if price(x+x[j]*d)@d>=0:
            step=x[j]
        else:
            lo,hi=0.,x[j]
            for _ in range(42):
                mid=(lo+hi)/2
                if price(x+mid*d)@d>0:
                    lo=mid
                else:
                    hi=mid
            step=(lo+hi)/2
        x+=step*d
    result=np.floor(GRID*x).astype(int)
    result[x.argmax()]+=GRID-result.sum()
    return result.tolist()


def certify(tab,portfolio,tickets):
    """Bound the possible increase after another change of mixture."""
    if (not tickets or any(type(t) is not int or t<0 for t in tickets)
            or sum(tickets)!=GRID or portfolio.dtype.kind not in "iu"
            or portfolio.shape!=(len(tickets),len(tab.size))
            or (portfolio<0).any() or (portfolio>tab.size).any()):
        raise ValueError("invalid portfolio")
    gains=[Q(0)]*len(tickets)
    means=[Q(0)]*len(R)
    for weight,c,row in zip(population(tab),tab.size,portfolio.T,strict=True):
        if not weight:
            continue
        a=[Q(int(z),int(c)) for z in row]
        p=sum(t*q for t,q in zip(tickets,a))/GRID
        for j,r in enumerate(R):
            means[j]+=weight*(1-(1-p)**r)
        price=weight*sum(r*(1-p)**(r-1) for r in R)/len(R)
        for j,q in enumerate(a):
            gains[j]+=price*(q-p)
    value=sum(means)/len(R)
    if max(gains)<0 or sum(t*g for t,g in zip(tickets,gains)):
        raise ArithmeticError("invalid tangent")
    return means,value,value+max(gains)
