"""Public black-box trigger testing. Checks use a second packed implementation."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from random import Random
import subprocess
import tempfile

import numpy as np

from . import stream_trigger as t
from .domain import HERE,seed
from .stream_peel_check import stages

K=6
METHODS=("posterior","warm","random","pair","constant","drive","many")


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"filter.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(HERE/"stream_posterior.cpp"),"-o",str(path)],check=True)
        lib=ct.CDLL(str(path))
        def array(dtype):
            return np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))
        i=array(np.int32)
        u=array(np.uint32)
        lib.filters.argtypes=[ct.c_int]*5+[u,i,array(np.uint64),i,array(np.int64),i]
        lib.filters.restype=ct.c_int
        lib.inspect.argtypes=[ct.c_int]*2+[u,i,i,i]
        lib.inspect.restype=ct.c_int
    return lib


def panel(key,d,b):
    rng=Random(seed(key,"network",d))
    return [(stages(rng,K,d),rng.randrange(K)) for _ in range(b)]


def tasks(panel):
    d=len(panel[0][0])
    for codes,g in panel:
        if len(codes)!=d or not 1<=d<=18 or not 0<=g<K or not isinstance(g,int):
            raise ValueError("task")
        for code in codes:
            t.p.check(code)
            if len(code)!=K:
                raise ValueError("ports")
    return np.array([t.masks(c) for c,_ in panel],np.uint32),np.array(
        [g for _,g in panel],np.int32)


def inspect(codes,tape):
    raw,_=tasks([(codes,0)])
    x=np.asarray(tape)
    if x.ndim!=1 or not x.size or x.dtype.kind not in "iu" or x.min()<0 or x.max()>=K:
        raise ValueError("input")
    a=np.ascontiguousarray(x,np.int32)
    z=np.empty_like(a)
    m=np.empty(len(codes),np.int32)
    ans=native().inspect(len(codes),len(a),raw,a,z,m)
    return (None if ans<0 else ans),z,m


def run(panel,key,cap,probes,tries,method):
    d=len(panel[0][0])
    raw,g=tasks(panel)
    n=len(panel)*tries
    if not (1<=tries<=128 and 1<=cap<=4096 and 1<=probes<=4096 and
            1<=n*cap*probes<2**30):
        raise ValueError("budget")
    words=np.full((n,probes,cap),-1,np.int32)
    when=np.empty(n,np.int32)
    nodes=np.empty(n,np.int64)
    keys=np.random.default_rng(seed(key,"attempts",d)).bit_generator.random_raw(n)
    e=native().filters(n,d,cap,probes,METHODS.index(method),raw.repeat(tries,0),
                       g.repeat(tries),keys,when,nodes,words)
    if e:
        raise ArithmeticError(f"posterior search {e}")
    return when.reshape(-1,tries),nodes,words.reshape(-1,tries,probes,cap)


def check(panel,when,words,full=True):
    calls=0
    for (codes,goal),r,a in zip(panel,when,words,strict=True):
        for k,tapes in zip(r,a,strict=True):
            end=k or len(tapes)
            if not 1<=end<=len(tapes) or (tapes[end:]!=-1).any():
                raise ValueError("probe count")
            for i in range(0 if full else end-1,end):
                hit=t.first(codes,tapes[i].tolist())==goal
                if hit!=(i+1==k):
                    raise ArithmeticError("packed replay")
                calls+=1
    return calls
