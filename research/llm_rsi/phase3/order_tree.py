"""Exact reach of the 52E intervention on a fixed set of assigned roots."""

import ctypes as ct
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import gap, order as o, warehouse
from .domain import HERE


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"order_tree.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC", str(HERE/"order_tree.cpp"),
                        "-o", str(lib)], check=True)
        ops = ct.CDLL(str(lib))
    ops.expand.argtypes = [ct.c_int]*2+[ct.c_void_p]*5
    ops.expand.restype = ct.c_int
    return ops


@dataclass
class Forest:
    roots: np.ndarray
    log: np.ndarray
    words: np.ndarray

    def verify(self, panel):
        jobs = warehouse.unpack(panel.raw)
        seen = [set() for _ in jobs]
        total = 0
        for i in np.flatnonzero((self.log[:,5]>0)&(self.log[:,5]<4)):
            j = i
            orders = []
            while j>=0:
                parent, depth, a, b, _, _ = self.log[j]
                orders.append((a,b))
                j = parent
            u, v = divmod(-int(j)-1,2)
            assert depth==1 and len(orders)==self.log[i,5] and orders[-1]==tuple(self.roots[u,v,:2])
            word = self.words[i,:jobs[u].length].tobytes()
            if word not in seen[u]:
                jobs[u].prefix(word)
                seen[u].add(word)
            times = gap.times(jobs[u],word)
            if any(times[a]>=times[b] for a,b in orders):
                raise ArithmeticError("invalid edge")
            total += 1
        return total

    def law(self, policy=o.ZERO):
        """Terminal probabilities for ideal independent Gumbels after each root."""
        parent, depth, _, _, ctx, cost = self.log.T
        v = np.eye(5)[cost,1:]
        for d in (3,2):
            ids = np.flatnonzero(depth==d)
            if not len(ids):
                continue
            p, z = parent[ids], policy[ctx[ids]]
            hi = np.full(len(v),-np.inf)
            np.maximum.at(hi,p,z)
            w = np.exp(z-hi[p])
            w /= np.bincount(p,weights=w)[p]
            np.add.at(v,p,v[ids]*w[:,None])
        root = depth==1
        res = np.zeros((2*len(self.roots),4))
        res[-1-parent[root]] = v[root]
        return res.reshape(-1,2,4)

    def min_cost(self):
        reachable = self.law()>0
        return np.eye(4)[reachable.argmax(2)]*reachable.any(2,keepdims=True)


def expand(panel, key):
    start = o.run(panel, key, teach=True, depth=1, strong=True)
    roots = start.log[:,:,0].copy()
    # Limit memory even if the clauses of many failures are extremely wide.
    room = min(2*panel.size*(1+gap.EDITS+gap.EDITS**2), 1<<20)
    log = np.empty((room,6),np.int32)
    words = np.empty((room,64),np.uint8)
    size = native().expand(panel.size, room, *(x.ctypes.data for x in
                           (panel.raw,panel.tapes,roots,log,words)))
    if size<0:
        raise ArithmeticError("invalid assignment or tree overflow")
    return Forest(roots,log[:size].copy(),words[:size].copy())


def preference(law):
    """Left wins, tie, right wins. All-zero row for missing comparisons."""
    a,b = law.transpose(1,0,2)
    m = a[:,:,None]*b[:,None,:]
    return np.column_stack([np.triu(m,1).sum((1,2)),m.trace(axis1=1,axis2=2),np.tril(m,-1).sum((1,2))])


def extremum(choices, score):
    """Sharp largest average signed score, grouped by number of kept comparisons."""
    choices = np.asarray(choices,bool)
    score = np.asarray(score,float)
    if choices.shape != (len(score),3) or not np.isfinite(score).all():
        raise ValueError("bad choices")
    keep = choices[:,0]|choices[:,2]
    best = np.maximum(np.where(choices[:,0],score,-np.inf),np.where(choices[:,2],-score,-np.inf))
    needed = keep & ~choices[:,1]
    opt = np.sort(best[keep & choices[:,1]])[::-1]
    totals = best[needed].sum()+np.r_[0.,opt.cumsum()]
    n = np.arange(len(totals))+needed.sum()
    return n[n>0],totals[n>0]/n[n>0]
