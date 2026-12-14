"""Finite-temperature beliefs for sharing intermediate pairs. No access to costs."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
from typing import NamedTuple

import numpy as np

from .domain import HERE,seed
from .factor_search import Batch


class Policy(NamedTuple):
    ticks: int=1
    first: int=8
    beta: float=6.
    alpha: float=.4
    gain: float=5.
    init: float=1.5

    def validate(self,job):
        if (job.n>1024 or len(job.rows)>100000 or not np.isfinite(self).all()
                or any(type(k) is not int or not 0<=k<=1024 for k in self[:2])
                or not (0<=self.beta<=100 and 0<self.alpha<=1 and 0<=self.gain<=1e4
                        and 0<=self.init<=100)):
            raise ValueError("belief settings")


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"belief.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(HERE/"factor_bp.cpp"),"-o",str(path)],check=True)
        lib=ct.CDLL(str(path))
    lib.bp.argtypes=([ct.c_void_p]+[ct.c_int]*3+[ct.c_void_p]*4+
                     [ct.c_int]*2+[ct.c_double]*4)
    lib.bp.restype=None
    lib.beliefs.argtypes=[ct.c_void_p]+[ct.c_int]*3+[ct.c_double]*3+[ct.c_void_p]
    lib.beliefs.restype=None
    return lib


def beliefs(job,policy):
    policy.validate(job)
    a=job.options
    out=np.full(job.n**2,-np.inf)
    native().beliefs(a.ctypes.data,job.n,len(job.rows),policy.first,policy.beta,
                     policy.alpha,policy.init,out.ctypes.data)
    return out


def run(job,policy,count,key):
    """Statistics are free choices, candidates scored and message updates."""
    policy.validate(job)
    if type(count) is not int or count<1:
        raise ValueError("attempt count")
    rows=job.options
    m=len(rows)
    keys=np.random.default_rng(seed("pair",key)).bit_generator.random_raw(count)
    words=np.full((count,m),-1,np.int32)
    lengths=np.empty(count,np.int32)
    stats=np.zeros((count,3))
    native().bp(rows.ctypes.data,job.n,m,count,keys.ctypes.data,words.ctypes.data,
                lengths.ctypes.data,stats.ctypes.data,*policy)
    return Batch(words,lengths,None,stats)
