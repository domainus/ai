"""Small exact certificates for rank, information cost, and guess noise."""

from fractions import Fraction as F
from itertools import combinations, product
from math import comb

import numpy as np

from . import panel_design as pd


def variance(rows,u,r):
    """Lower bound for fair unknown signs and a random r-set. Attainment needs a design."""
    if rows<2 or rows%2 or not 0<=r<=u:
        raise ValueError("panel dimensions")
    p=F(1,2**r)
    pairs=comb(rows,2)
    a,extra=divmod(2*u*comb(rows//2,2),pairs)
    agreements=(pairs-extra)*comb(a,r)+extra*comb(a+1,r)
    return p*(rows+F(2*agreements,comb(u,r)))/rows**2-p*p


def rank_mod(a,p=1009):
    """A nonzero minor modulo a prime lower-bounds integer rank."""
    z=a.astype(np.int64)%p
    rank=0
    for col in range(z.shape[1]):
        nz=np.flatnonzero(z[rank:,col])
        if not len(nz):
            continue
        j=rank+nz[0]
        z[[j,rank]]=z[[rank,j]]
        inv=pow(int(z[rank,col]),-1,p)
        z[rank]=(z[rank]*inv)%p
        z[rank+1:] = (z[rank+1:]-z[rank+1:,col,None]*z[rank])%p
        rank+=1
    return rank


def positive(a):
    """Fraction-free elimination. Sylvester's criterion with exact leading minors."""
    z=a.astype(object)
    prev=1
    if not np.array_equal(a,a.T):
        raise ValueError("matrix")
    while len(z):
        if z[0,0]<=0:
            return False
        t=(z[1:,1:]*z[0,0]-z[1:,0,None]*z[0,1:])
        if (t%prev).any():
            raise ArithmeticError("inexact division")
        z,prev=t//prev,z[0,0]
    return True


def ranks():
    rows={}
    for count,floor in [(0,6),(1,0),(2,2),(6,4)]:
        x,h=pd.template(9040,48,20,69,count)
        z=1-x
        if not (z.sum(1)==28).all():
            raise ArithmeticError("budget")
        if h is not None:
            for row,labels in zip(z,h,strict=True):
                w=1-2*pd.signs(labels[row!=0]).astype(int)
                if not np.array_equal(w@w.T,32*np.eye(8,dtype=int)-4):
                    raise ArithmeticError("not tight")
        gram=z.T@z
        rank=rank_mod(z-z[:1])
        if rank!=(41 if count==1 else 47):
            raise ArithmeticError("rank")
        if floor and not positive(gram-floor*np.eye(48,dtype=int)):
            raise ArithmeticError("small eigenvalue")
        rows[count]=[rank,floor]
    return rows


def exhaustive():
    """All 4-row, 3-column panels, all possible words, every r-set."""
    seen=0
    minima=[F(1)]*4
    for entries in product((0,1),repeat=12):
        for r in range(4):
            energy=0
            for cols in combinations(range(3),r):
                counts=[0]*(2**r)
                for i in range(4):
                    cell=sum(entries[i*3+c]<<j for j,c in enumerate(cols))
                    counts[cell]+=1
                energy+=sum(x*x for x in counts)
            risk=F(energy,16*comb(3,r)*2**r)-F(1,4**r)
            minima[r]=min(minima[r],risk)
            seen+=1
    if minima!=[variance(4,3,r) for r in range(4)]:
        raise ArithmeticError("nonattainment")
    return seen


if __name__=="__main__":
    print(exhaustive(),ranks(),[variance(8,28,r) for r in range(1,10)])
