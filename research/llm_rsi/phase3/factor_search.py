"""Compile repeated sums, with the likelihood score of each whole program."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE, seed
from .factors import emit, verify

CAP = 8
CONTEXT = [(d,a,b) for d in range(1,CAP+1) for a in range(1,CAP+1)
           for b in range(a,CAP+1)]
DIM = len(CONTEXT)
IDS = np.full((CAP+1,)*3,-1,dtype=np.int32)
for i, (d, a, b) in enumerate(CONTEXT):
    IDS[d,a,b] = IDS[d,b,a] = i


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"factor.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(HERE/"factor.cpp"),"-o",str(path)],check=True)
        c = ct.CDLL(str(path)).factor
    c.argtypes = [ct.c_void_p]*3 + [ct.c_int]*7 + [ct.c_void_p]*5
    c.restype = None
    return c


@dataclass
class Batch:
    words: np.ndarray
    sizes: np.ndarray
    gradient: np.ndarray | None
    info: np.ndarray
    steps: np.ndarray | None = None

    def replay(self, job):
        for w, n in zip(self.words,self.sizes,strict=True):
            program = emit(job,w[:n].tolist())
            if not verify(job,program,int(n)+len(job.rows)):
                raise ArithmeticError("unsound program")


def run(job, table, count, key, peel=True, gradient=False, *, detail=False):
    t = np.ascontiguousarray(table,dtype=np.float64)
    if (t.shape != (DIM,) or type(count) is not int or count < 1 or job.n>1024
            or len(job.rows)>100000 or not np.isfinite(t).all() or np.max(abs(t))>1e6):
        raise ValueError("task or policy")
    k = len(job.rows)
    r = job.options
    keys = np.random.default_rng(seed("pair",key)).bit_generator.random_raw(count)
    words = np.full((count,k),-1,dtype=np.int32)
    sizes = np.zeros(count,dtype=np.int32)
    info = np.zeros((count,3))
    if detail:
        # Per-step scores and chosen probability. Forced steps stay all zero.
        g = np.zeros((count,k,DIM+1))
    else:
        g = np.zeros((count,DIM)) if gradient else None
    native()(r.ctypes.data,t.ctypes.data,IDS.ctypes.data,CAP,DIM,job.n,k,count,int(peel),int(bool(detail)),
             keys.ctypes.data,words.ctypes.data,sizes.ctypes.data,
             g.ctypes.data if g is not None else None,info.ctypes.data)
    if detail:
        return Batch(words,sizes,g[:,:,:DIM].sum(1) if gradient else None,info,g)
    return Batch(words,sizes,g,info)


def local(name):
    d, a, b = np.array(CONTEXT,float).T
    return {"count": np.ones_like(d), "scarce": 1/b, "average": 2/(a+b),
            "both": 1/np.sqrt(a*b), "mass": 1/(1+(a/d)**2+(b/d)**2),
            "dual": d/(a+b+d), "discount": 1-(a+b)/20}[name]
