"""Exact counterfactual cost on small public compiler jobs."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE
from . import factors as f


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"cover.so"
        subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC",
                        str(HERE/"factor_exact.cpp"),"-o",str(path)],check=True)
        call=ct.CDLL(str(path)).cover_size
    call.restype=None
    call.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int]+[ct.c_void_p]*3
    return call


def solve(job, actions=(-1,)):
    m=len(job.rows)
    if not 1<=m<=64 or not 3<=job.n<=1024:
        raise ValueError("exact job size")
    rows=job.options
    raw=np.asarray(actions)
    if (raw.ndim!=1 or not len(raw) or raw.dtype.kind not in "iu" or len(raw)>3*m+1 or not
            ((raw==-1)|np.isin(raw,rows)).all()):
        raise ValueError("invalid forced pair")
    force=np.ascontiguousarray(raw,np.int32)
    k=len(force)
    out=np.zeros(k,np.int32)
    words=np.full((k,m),-1,np.int32)
    nodes=np.zeros(k,np.int64)
    native()(rows.ctypes.data,job.n,m,force.ctypes.data,k,out.ctypes.data,
             words.ctypes.data,nodes.ctypes.data)
    for w,l,a in zip(words,out,force,strict=True):
        if (not 1<=l<=m or (a>=0 and w[0]!=a) or
                not f.verify(job,f.emit(job,w[:l].tolist()),int(l)+m)):
            raise ArithmeticError("bad witness")
    return out,words,nodes
