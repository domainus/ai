"""A known-positive group of column pairs can be searched by suffix tests."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import unique as u

METHODS=("offered","exhaustive","stars","all_stars")


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"split.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(u.HERE/"unique_split.cpp"),"-o",str(path)],check=True)
        binary=ct.CDLL(str(path))
    def vector(kind):
        return np.ctypeslib.ndpointer(dtype=kind,flags=("C_CONTIGUOUS","ALIGNED"))
    edge,record=vector(np.uint64),vector(np.uint32)
    binary.split_keys.argtypes=[ct.c_int]*4+[edge,edge,record,edge]
    binary.one_key.argtypes=[ct.c_int]*2+[edge,edge,edge,record,edge]
    return binary


def arrays(n,truth,tape,active=None):
    m=len(u.pairs(n))
    b=len(truth)
    if (not 1<=b<=500000 or truth.shape!=(b,) or tape.shape!=(b,)
            or truth.dtype!=np.uint64 or tape.dtype!=np.uint64 or truth.max()>=1<<m):
        raise ValueError("invalid experiment rows")
    if active is not None and (active.shape!=(b,) or active.dtype!=np.uint64
                               or active.max()>=1<<m or not truth.all() or (truth&~active).any()):
        raise ValueError("need a true pair in the focus and no outside pair")
    return b


def isolate(n,active,truth,tape):
    b=arrays(n,truth,tape,active)
    probes=np.zeros((b,7),np.uint32)
    summary=np.zeros((b,3),np.uint64)
    err=native().one_key(n,b,np.ascontiguousarray(active),np.ascontiguousarray(truth),
                         np.ascontiguousarray(tape),probes,summary)
    if err:
        raise ArithmeticError(f"edge isolation {err}")
    return probes,summary


def run(n,truth,tape,t,method):
    b=arrays(n,truth,tape)
    if type(t) is not int or not 1<=t<=u.CAP:
        raise ValueError("test count")
    probes=np.zeros((b,t),np.uint32)
    r=np.zeros((b,9),np.uint64)
    err=native().split_keys(n,b,t,METHODS.index(method),np.ascontiguousarray(truth),
                            np.ascontiguousarray(tape),probes,r)
    if err:
        raise ArithmeticError(f"test strategy {err}")
    tr=u.Trace(probes,*r[:,:4].T,None,None,None)
    info={k:int(col.sum()) for k,col in zip(("scored","focuses","splits","bound","slots"),r[:,4:].T)}
    return tr,info
