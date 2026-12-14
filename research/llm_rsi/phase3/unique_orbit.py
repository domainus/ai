"""Exact pass rates for SQL strategies randomized by independent column relabeling."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from math import comb
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import unique_sweep as sweep

u=sweep.u
MAX=6


@lru_cache(None)
def library():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"orbit.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(u.HERE/"unique_orbit.cpp"),"-o",str(path)],check=True)
        obj=ct.CDLL(str(path))
    def vector(kind):
        return np.ctypeslib.ndpointer(dtype=kind,flags=("C_CONTIGUOUS","ALIGNED"))
    edge,index=vector(np.uint64),vector(np.uint8)
    obj.orbit_labels.argtypes=[ct.c_int,index,edge]
    obj.orbit_census.argtypes=[ct.c_int]*4+[ct.c_uint64,vector(np.float64),vector(np.int32),
                                          index,edge,edge]
    return obj


@dataclass(frozen=True)
class Orbits:
    n: int
    representatives: np.ndarray
    size: np.ndarray
    labels: np.ndarray

    def rungs(self):
        return np.bitwise_count(self.representatives)

    def grade(self,hits):
        if hits.shape!=self.size.shape or (hits<0).any() or (hits>self.size).any():
            raise ValueError("invalid leaf census")
        k=self.rungs()
        p=hits/self.size
        rows=[]
        for i in sweep.s.SIZES:
            take=k==i
            f=1-(1-p[take,None])**np.array([1,4,16])
            rows.append(np.average(f,weights=self.size[take],axis=0))
        return np.array(rows)


@lru_cache(maxsize=3)
def orbits(n):
    m=len(u.pairs(n))
    labels=np.zeros(sum(comb(m,k) for k in range(MAX+1)),np.uint8)
    out=np.zeros((256,2),np.uint64)
    end=library().orbit_labels(n,labels,out)
    if not 1<=end<256 or labels.min()!=1 or labels.max()!=end:
        raise ArithmeticError("orbit labels")
    masks,size=out[1:end+1].T.copy()
    for k in range(MAX+1):
        if size[np.bitwise_count(masks)==k].sum()!=comb(m,k):
            raise ArithmeticError("incomplete orbit partition")
    for a in (labels,masks,size):
        a.setflags(write=False)
    return Orbits(n,masks,size,labels)


def census(n,t,method,tape):
    if type(t) is not int or not 1<=t<=24 or type(tape) is not int or not 0<=tape<1<<64:
        raise ValueError("depth or tape")
    tab=orbits(n)
    if method in sweep.d.METHODS:
        mode=sweep.d.METHODS.index(method)
        coef,terms=u.rule(),()
    else:
        mode=-1
        coef,terms=sweep.fixed(method)
    info=np.zeros(2,np.uint64)
    hits=np.zeros(256,np.uint64)
    err=library().orbit_census(n,t,mode,len(terms),tape,coef,u.terms(terms),tab.labels,hits,info)
    x=hits[1:len(tab.size)+1]
    if err or (x>tab.size).any() or x.sum()>1<<t:
        raise ArithmeticError("invalid tree")
    return x,dict(branches=int(info[0]),leaves=int(info[1]))


def relabel(n,graphs,order):
    """Return the graphs seen by the nominal solver after permuting the columns."""
    indices=u.pairs(n)
    if (graphs.dtype!=np.uint64 or graphs.ndim!=1 or (graphs>=1<<len(indices)).any()
            or order.dtype.kind not in "iu" or order.shape!=(len(graphs),n)
            or not np.all(np.sort(order,axis=1)==np.arange(n))):
        raise ValueError("need one permutation per graph")
    result=np.zeros_like(graphs)
    fields=np.uint32(1)<<order.astype(np.uint32)
    masks=u.masks(n)
    for e,(i,j) in enumerate(indices):
        result|=((graphs>>e)&1)*masks[fields[:,i]|fields[:,j]]
    return result
