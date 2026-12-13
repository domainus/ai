"""Teaching by linking new choices to predictions on distinct reference sites."""
from math import comb, fsum, log

import numpy as np

from .twins import P

D, M, N, K = 16,16,48,4


def binomial(n,p):
    """Float probabilities for the experiment. Use the same polynomial on small rationals."""
    if type(n) is not int or n<0 or not 0<=p<=1:
        raise ValueError("binomial")
    if n<=80 or p in (0,1) or not isinstance(p,float):
        return [comb(n,j)*p**j*(1-p)**(n-j) for j in range(n+1)]
    # Scale from the mode. The tails need not fit in a single intermediate.
    j = int((n+1)*p)
    v = np.ones(n+1)
    for i in range(j,n):
        v[i+1] = v[i]*((n-i)*p)/((i+1)*(1-p))
    for i in range(j,0,-1):
        v[i-1] = v[i]*(i*(1-p))/((n+1-i)*p)
    return v/v.sum()


def top(m,n,p):
    """Chance the planted option wins given its count, with uniform ties."""
    if type(m) is not int or m<2:
        raise ValueError("width")
    below,out = 0,[]
    for mass in binomial(n,p):
        up = below+mass
        out.append(sum(up**i*below**(m-1-i) for i in range(m))/m)
        below = up
    return out


def panel(m=M,n=N,p=P):
    win = top(m,n,p)
    return [sum(x*y for x,y in zip(win[j:],binomial(n-j,p),strict=True)) for j in range(n+1)]


def census(m=M,n=N,p=P,d=D):
    if type(d) is not int or d<2:
        raise ValueError("reference width")
    win = top(m,d*n,p)
    return sum(x*y for x,y in zip(win[n:],binomial(n*(d-1),p),strict=True))


def rate(values,h):
    return sum(x*y for x,y in zip(values,binomial(len(values)-1,h),strict=True))


def boundary(above,left=0.,right=1.):
    if above(left) or not above(right):
        raise ValueError("missing crossing")
    for _ in range(42):
        mid = (left+right)/2
        if above(mid):
            right = mid
        else:
            left = mid
    return float(left),float(right)


def information(d,h,p,r,logarithm=log,add=fsum):
    """KL of a planted row vs a random row, in nats, at one reference."""
    if (type(d) is not int or d<2 or type(r) is not int or not 1<=r<=d
            or not 1/d<=h<=1 or not 0<p<1):
        raise ValueError("reference model")
    t = (1-h)/(d-1)
    def term(b,k):
        l = (d-r)*t+(h*b+t*k)/p
        return l*logarithm(l) if l>0 else 0.
    return add(z*((1-p)*term(0,k)+p*term(1,k)) for k,z in enumerate(binomial(r-1,p)))


def transitions(m=M,n=N,d=D,p=P):
    win,all_links = panel(m,n,p),census(m,n,p,d)
    switches = {}
    for c in (0,20,59,100,200,400):
        def prefer_one(h):
            return (d+c)*information(d,h,p,1)>(1+c)*information(d,h,p,d)
        switches[str(c)] = boundary(prefer_one,1/d)
    return dict(single=boundary(lambda h:rate(win,h)>all_links),
                whole=boundary(lambda h:rate([v**K for v in win],h)>all_links**K),
                census=float(all_links),information=switches)
