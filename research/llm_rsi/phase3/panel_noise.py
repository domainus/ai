"""Conditional SQL practice score MSE. Average over independent column signs and placements."""

from fractions import Fraction as F
from functools import lru_cache
from math import comb

import numpy as np


def agreement(method,c):
    """Two distinct guess rows agree on c common unresolved coordinates."""
    if method=="raw":
        return F(1,2**c)
    if method=="balanced":
        return F(3,7)**c
    if method=="shared":
        return F(3*comb(20,c)+4*comb(21,c),7*comb(48,c))
    if method in ("locked","fresh"):
        return F(comb(12,c),comb(28,c))
    raise ValueError("unknown agreement law")


@lru_cache(None)
def covariance(method,k,z):
    """Two reports of size k share z streams. Random 28 of 48 are unresolved."""
    if not 0<=z<=k<=9:
        raise ValueError("unexpected report sizes")
    total=F(0)
    for c in range(z+1):
        factor=F(2**c,8)*(1+7*agreement(method,c))-1
        for t in range(2*(k-z)+1):
            ways=comb(z,c)*comb(2*(k-z),t)*comb(48-2*k+z,28-c-t)
            total+=F(ways,2**(2*c+t))*factor
    return total/comb(48,28)


def predict(method,k,reports):
    if method=="exact":
        return 0.
    if reports.ndim!=2 or not (np.bitwise_count(reports)==k).all():
        raise ValueError("report mix")
    overlap=np.bitwise_count(reports[:,:,None]&reports[:,None,:])
    tab=np.array([float(covariance(method,k,z)) for z in range(k+1)])
    return float(tab[overlap].mean())
