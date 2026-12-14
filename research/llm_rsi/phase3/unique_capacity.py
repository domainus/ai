"""Common-schema retry region for a solver limited to t binary observations."""

from fractions import Fraction as Q
from math import comb

COUNTS=tuple(comb(55,k) for k in range(3,7))
R=(1,4,16)


def assign(counts,capacity,profits):
    """Fraction of schemas in each stratum under a linear reward."""
    out=[Q(0)]*len(counts)
    left=Q(capacity)
    for j in sorted(range(len(counts)),key=lambda i:-profits[i]/counts[i]):
        mass=min(left,counts[j])
        out[j]=Q(mass,counts[j])
        left-=mass
    return out


def region(counts,capacity,weights):
    """Return a feasible allocation and a rational supporting upper bound."""
    if (not counts or any(type(n) is not int or n<=0 for n in counts)
            or type(capacity) is not int or capacity<=0 or len(weights)!=len(R)
            or any(x<0 for x in weights) or not sum(weights)):
        raise ValueError("positive counts, budget and nonnegative retry weights")
    weights=[Q(x)/sum(map(Q,weights)) for x in weights]

    def value(p):
        return sum(w*(1-(1-p)**r) for r,w in zip(R,weights))

    def slope(p):
        return sum(w*r*(1-p)**(r-1) for r,w in zip(R,weights))

    def index(price,size):
        if price*size>=sum(rr*w for rr,w in zip(R,flt)):
            return 0.
        if price*size<=flt[0]:
            return 1.
        lo,hi=0.,1.
        for _ in range(42):
            m=(lo+hi)/2
            if flt[0]+4*flt[1]*(1-m)**3+16*flt[2]*(1-m)**15>=price*size:
                lo=m
            else:
                hi=m
        return lo

    flt=list(map(float,weights))
    if weights[0]==1 or capacity>=sum(counts):
        p=assign(counts,capacity,weights[:1]*len(counts))
    else:
        lo,hi=0.,16/min(counts)
        for _ in range(75):
            price=(lo+hi)/2
            if sum(n*index(price,n) for n in counts)<=capacity:
                hi=price
            else:
                lo=price
        # The search proposes the point. Only rational feasibility and tangents certify it.
        p=[Q(int(index(hi,n)*2**36),2**36) for n in counts]
    if (not all(0<=x<=1 for x in p) or sum(n*x for n,x in zip(counts,p))>capacity):
        raise ArithmeticError("infeasible")
    slopes=list(map(slope,p))
    best=assign(counts,capacity,slopes)
    lower=sum(map(value,p))/len(p)
    upper=lower+sum(z*(y-x) for x,y,z in zip(p,best,slopes))/len(p)
    if not 0<=upper-lower<Q(1,10**6):
        raise ArithmeticError("loose bound")
    return p,lower,upper


def certificate(t=22):
    out=[]
    for w in ((1,0,0),(0,1,0),(0,0,1),(1,1,1)):
        p,l,u=region(COUNTS,1<<t,w)
        out.append(dict(weights=w,allocation=list(map(str,p)),floor=int(l*10**8),
                        ceil=-int((-u*10**8)//1)))
    return out
