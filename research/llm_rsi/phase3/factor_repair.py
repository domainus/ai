"""Measure a rollback and one prohibited action on the residual program."""

import ctypes as ct
from types import SimpleNamespace
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE, seed
from . import factors as f, factor_bp as bp


@lru_cache(None)
def engine():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"repair.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(HERE/"factor_repair.cpp"),"-o",str(path)],check=True)
        call=ct.CDLL(str(path)).repair
    call.argtypes=([ct.c_void_p,ct.c_int,ct.c_int,ct.c_uint64,ct.c_int]
                   +[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_double]*4)
    call.restype=ct.c_int
    return call


@dataclass
class Result:
    word: np.ndarray
    trace: np.ndarray | None
    work: np.ndarray


def solve(n,rows,key,policy=bp.Policy(),*,ban=-1,record=False):
    rows=np.asarray(rows)
    if (type(n) is not int or not 3<=n<=1024 or rows.dtype.kind not in "ui"
            or rows.ndim!=2 or rows.shape[1]!=3 or not 1<=len(rows)<=100000
            or not -1<=ban<n*n or (record and ban!=-1)
            or rows.min()<0 or rows.max()>=n*n or (rows[:,1:]<=rows[:,:-1]).any()):
        raise ValueError("invalid program")
    policy.validate(SimpleNamespace(n=n,rows=rows))
    m=len(rows)
    rows=np.ascontiguousarray(rows,dtype=np.int32)
    w=np.empty(m,np.int32)
    work=np.zeros(4,np.int64)
    tr=np.zeros((m,10)) if record else None
    k=engine()(rows.ctypes.data,n,m,key,ban,w.ctypes.data,
               None if tr is None else tr.ctypes.data,work.ctypes.data,*policy)
    if not 1<=k<=m or ban in w[:k]:
        raise ArithmeticError("bad proposal")
    return Result(w[:k],tr[:k] if record else None,work)


class Trace:
    def __init__(self,job,key,policy=bp.Policy()):
        policy.validate(job)
        self.job=job
        self.n=job.n
        self.policy=policy
        self.rows=job.options
        self.key=key
        self.tape=int(np.random.default_rng(seed("pair",key)).bit_generator.random_raw())
        self.base=solve(job.n,self.rows,self.tape,policy,record=True)
        self.word=self.base.word
        order=np.full(job.n**2,len(self.word),np.int32)
        order[self.word]=np.arange(len(self.word))
        self.order=np.sort(order[self.rows],axis=1)
        self.covered=self.order[:,0]
        self.free=np.flatnonzero(self.base.trace[:,0])
        if self.covered.max()>=len(self.word) or not np.isfinite(self.base.trace).all():
            raise ArithmeticError("incomplete program")

    def revise(self,i,key,*,ban=True):
        if not isinstance(i,(int,np.integer)) or not 0<=i<len(self.word):
            raise ValueError("revision point")
        rows=self.rows[self.covered>=i]
        q=int(self.word[i]) if ban else -1
        out=solve(self.n,rows,seed("patch",key),self.policy,ban=q)
        out.word=np.concatenate([self.word[:i],out.word])
        return out

    def check(self,word):
        return f.verify(self.job,f.emit(self.job,word.tolist()),len(word)+len(self.rows))

    def features(self):
        live=self.free
        x=self.base.trace[live]
        ab=self.order
        private=ab[:,1]==len(self.word)
        count=np.bincount(ab[private,0],minlength=len(self.word))[live]
        return np.column_stack([x,live/len(self.word),count,count/x[:,2]])
