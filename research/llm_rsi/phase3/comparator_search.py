"""Native backward search with tri-state outcomes and independent replay."""

import ctypes as ct
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .comparator import Network
from .domain import HERE


@cache
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"back.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(HERE/"comparator.cpp"),"-o",str(path)],check=True)
        lib=ct.CDLL(str(path))
        def array(dtype):
            return np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))
        a,i=array(np.int32),ct.c_int
        lib.inverse.argtypes=[i,i,a,a,i,array(np.uint64),i,i,i,a,array(np.int64)]
        lib.inverse.restype=None
    return lib


def solve(job,keys,*,limit=1024,order="late",branch="coin",replay=True):
    if not isinstance(job,Network) or job.n*len(job.layers)>20000 or not 0<=limit<2**31:
        raise ValueError("native search limit")
    w=np.array(job.layers,np.int32)
    y=np.array(job.target,np.int32)
    keys=np.ascontiguousarray(keys,dtype=np.uint64).reshape(-1)
    x=np.full((len(keys),job.n),-1,dtype=np.int32)
    c=np.zeros((len(keys),5),dtype=np.int64)
    policy=("late","tight","any","early","sure").index(order)
    value=("coin","prior","mode","sample").index(branch)
    native().inverse(job.n,len(w),w,y,len(keys),keys,limit,policy,value,x,c)
    if replay:
        for row in x[c[:,0]==1]:
            if job.front(row)!=job.target:
                raise ArithmeticError("false witness")
    return x,c
