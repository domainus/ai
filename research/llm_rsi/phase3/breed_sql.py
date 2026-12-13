"""Public report portfolios. Only a vector of scalar scores leaves each workshop."""

from dataclasses import dataclass

import numpy as np

from .domain import seed


def bits(n):
    if not 1<=n<=64:
        raise ValueError("stream count")
    return np.uint64(1)<<np.arange(n,dtype=np.uint64)


def mask(x):
    return (bits(x.shape[-1])*x.astype(np.uint64)).sum(-1)


def choose(x,cost):
    if not 1<=cost<x.shape[-1]:
        raise ValueError("calibration budget")
    # Coordinates can tie. Use stable priority order, lower index first.
    return bits(x.shape[-1])[np.argsort(-x,axis=-1,kind="stable")[...,:cost]].sum(-1)


def jobs(rng,n,k,number):
    """Two reporting teams. Each draws heavily from its own overlapping service pool."""
    permutation = rng.permutation(n)
    spread = rng.uniform(.31,.46)
    share = rng.uniform(.55,.9)
    pools = np.full((2,n),.055)
    size = max(k+2,round(n*spread))
    start = rng.integers(size//2,size+1)
    pools[0,permutation[:size]] = 1.
    pools[1,permutation[(np.arange(size)+start)%n]] = 1.
    result = []
    for _ in range(20):
        team = (rng.random(2*number)>share).astype(int)
        ranks = rng.exponential(size=(len(team),n))/pools[team]
        selected = choose(-ranks,k)
        result.extend(int(x) for x in selected)
        if len(set(result))>=number:
            return np.array(list(dict.fromkeys(result))[:number],np.uint64)
    raise ValueError("too few distinct reports")


@dataclass(frozen=True)
class Shop:
    n: int
    cost: int
    practice: np.ndarray
    client: np.ndarray
    fit_errors: np.ndarray
    test_errors: np.ndarray
    start: np.ndarray
    noise: np.ndarray


def shop(key,n,k,cost,batch,rounds=5,pairs=6,m=32,tries=8):
    """The same queries and independent guesses can be replayed for every method."""
    rng = np.random.default_rng(seed("report-shop",key))
    manifests = np.stack([jobs(rng,n,k,2*m) for _ in range(batch)])
    wrong = mask(rng.integers(0,2,(batch,2*tries,n),dtype=np.uint8))
    return Shop(n,cost,manifests[:,:m],manifests[:,m:],wrong[:,:tries],wrong[:,tries:],
                rng.normal(size=(batch,n)),rng.normal(size=(rounds,batch,pairs,n)))


def rate(probed,reports,errors=None):
    """Shape (procedures, installations, proposals). A paid probe always resolves a stream."""
    missing = ~probed[...,None]&reports[None,:,None,:]
    if errors is None:
        return np.ldexp(1.,-np.bitwise_count(missing).astype(np.int16)).mean(-1)
    kept = np.zeros(probed.shape,dtype=np.int64)
    for row in errors.T:
        kept += ((missing&row[None,:,None,None])==0).sum(-1)
    return kept/(reports.shape[1]*errors.shape[1])


def service(s,points,mode):
    if mode not in ("strong","blind"):
        raise ValueError("observation")
    return rate(choose(points,s.cost),s.practice,s.fit_errors if mode=="blind" else None)


def quality(s,answer,mode):
    return rate(answer,s.client,s.test_errors if mode=="blind" else None)
