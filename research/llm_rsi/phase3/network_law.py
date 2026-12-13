"""Label-free single-return accuracy estimates for the public test producer."""
from fractions import Fraction as F
from itertools import combinations
from math import ceil, comb

import numpy as np


def effective(p):
    # NumPy draws j/2**24. The density comparison uses a float64 array.
    if not 0<float(p)<1:
        raise ValueError("invalid probability")
    return F(ceil(F(float(p))*2**24),2**24)


def moments(k,m,p,r):
    if not 0<p<1 or k<2 or m<2 or not 0<=r<=k:
        raise ValueError("invalid probe")
    c = comb(k,2)
    mu = m**k*p**c
    bound = sum((comb(k,j)*(m-1)**j*p**(c-comb(k-j,2)) for j in range(r+1,k+1)),F(0))/2
    return mu,bound


def alternatives(board, solution):
    """Count feasible words at distance zero, one and two from one feasible word."""
    k,m,d = board.shape
    if d!=k or solution.shape!=(k,) or (solution<0).any() or (solution>=m).any():
        raise ValueError("bad center")
    rows = board[np.arange(k),solution]
    changed = [(1<<m)-1 ^ (1<<int(y)) for y in solution]
    # One mask for changing i when j is also allowed to change.
    valid = [[0]*k for _ in range(k)]
    singles = 0
    for i in range(k):
        prefix = [changed[i]]
        for j,v in enumerate(rows[:,i]):
            prefix.append(prefix[-1] if j==i else prefix[-1]&int(v))
        singles += prefix[-1].bit_count()
        suffix = changed[i]
        for j in reversed(range(k)):
            valid[i][j] = prefix[j]&suffix
            if i!=j:
                suffix &= int(rows[j,i])
    pairs = 0
    for i,j in combinations(range(k),2):
        rest = valid[i][j]
        while rest:
            a = (rest&-rest).bit_length()-1
            pairs += (valid[j][i]&int(board[i,a,j])).bit_count()
            rest &= rest-1
    return 1,singles,pairs


def null(rng,n,k,m,density):
    """Independent Bernoulli edge draws, without any required assignments."""
    a,b = np.triu_indices(k,1)
    threshold = np.full((n,1,1,1),density,np.float64)
    x = rng.random((n,len(a),m,m),dtype=np.float32)<threshold
    out = np.zeros((n,k,m,k),np.uint64)
    weights = 1<<np.arange(m,dtype=np.uint64)
    out[:,a,:,b] = (x@weights).transpose(1,0,2)
    out[:,b,:,a] = (x.swapaxes(-1,-2)@weights).transpose(1,0,2)
    return out
