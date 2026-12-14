"""Fixed beam control and an implementation-independent circuit replay."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from . import xor as x


@lru_cache(None)
def functions():
    lib=x.native()
    def arg(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))
    u,i,k=map(arg,(np.uint32,np.int32,np.uint64))
    lib.beam.argtypes=[ct.c_int]*5+[u,k,i,i,i]
    lib.replay.argtypes=[ct.c_int]*3+[u,i,u,i]
    lib.beam.restype=lib.replay.restype=ct.c_int
    return lib


def beam(rows,keys,t,width,unique=True):
    rows=x.matrices(rows)
    keys=np.ascontiguousarray(keys,np.uint64)
    b,n=rows.shape
    if keys.shape!=(b,) or not 1<=t<=n*(n-1) or not 1<=width<=16:
        raise ValueError("beam dimensions")
    ok=np.empty(b,np.int32)
    words=np.full((b,t),-1,np.int32)
    work=np.zeros((b,2),np.int32)
    if functions().beam(n,b,t,width,int(unique),rows,keys,ok,words,work):
        raise ValueError("beam requires tight public targets")
    return ok.astype(bool),words,work


def replay(rows,words,tests):
    rows=x.matrices(rows)
    b,n=rows.shape
    words=np.asarray(words)
    if (words.ndim!=2 or words.shape[0]!=b or not 1<=words.shape[1]<=n*(n-1)
            or words.dtype.kind not in "iu" or words.min()< -1 or words.max()>=4*n):
        raise ValueError("circuit shape or moves")
    tests=np.ascontiguousarray(tests,np.uint32)
    if tests.shape!=(b,):
        raise ValueError("need one input per circuit")
    stats=np.empty((b,3),np.int32)
    if functions().replay(n,b,words.shape[1],rows,np.ascontiguousarray(words,np.int32),tests,stats):
        raise ValueError("missing gate or invalid padding")
    return stats
