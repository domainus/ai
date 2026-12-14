"""Mandatory first gates and transferable refutations for exact XOR synthesis."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import xor as x

MODES=("all","cut","lift")


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"fence.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(x.HERE/"fence.cpp"),"-o",str(path)],check=True)
        lib=ct.CDLL(str(path))
    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))
    u,k,i,f=map(array,(np.uint32,np.uint64,np.int32,np.float64))
    lib.fences.argtypes=[ct.c_int]*2+[u,k,i]
    lib.prove.argtypes=[ct.c_int]*7+[u,k,f,i,i,k]
    return lib


def fences(a):
    """Per cut, return side, first and last boundary, drops and two read masks."""
    a=x.matrices(a)
    b,n=a.shape
    cuts=np.zeros((b,2*n,6),np.uint64)
    count=np.empty(b,np.int32)
    if native().fences(n,b,a,cuts,count):
        raise ValueError("singular matrix")
    return cuts,count


@dataclass
class Result:
    status:np.ndarray  # -1 refuted, 0 out of budget, 1 synthesized
    visits:np.ndarray
    actions:np.ndarray
    forced:np.ndarray
    failures:np.ndarray
    jumps:np.ndarray
    hits:np.ndarray
    paths:np.ndarray
    reads:np.ndarray


def prove(a,t,cap,mode="lift",*,keys=None,w=None,cache=0):
    """Depth-first, expanding at most cap nonterminal states. No keys means ID order."""
    a=x.matrices(a)
    b,n=a.shape
    if not (1<=t<=n*(n-1) and 1<=cap<=10**7 and 0<=cache<=2**18):
        raise ValueError("budget")
    if (keys is None)!=(w is None):
        raise ValueError("need both tape and weights for stochastic order")
    ordered=keys is None
    keys=np.zeros(b,np.uint64) if ordered else np.ascontiguousarray(keys,np.uint64)
    w=x.rule() if ordered else np.ascontiguousarray(w,float)
    if keys.shape!=(b,) or w.shape!=(x.D,) or not np.isfinite(w).all() or abs(w).max()>1e5:
        raise ValueError("policy or tape")
    obs=np.empty((b,7),np.int32)
    paths=np.full((b,t),-1,np.int32)
    reads=np.empty((b,2),np.uint64)
    if native().prove(n,b,t,cap,MODES.index(mode),cache,ordered,
                      a,keys,w,paths,obs,reads):
        raise ValueError("singular matrix or wrong H")
    return Result(*obs.T,paths,reads)
