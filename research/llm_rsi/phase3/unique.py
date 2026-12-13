"""Active testing for SQL UNIQUE constraints, on public data only."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sqlite3
import subprocess
import tempfile

import numpy as np

from .domain import HERE,seed

OFFERS=16
CUES="BPIMSGDLAKHNVERFCTUZ"
D=len(CUES)
CAP=32


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"unique.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(HERE/"unique.cpp"),"-o",str(path)],check=True)
        fn=ct.CDLL(str(path)).study_keys
    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))
    u,i,d=array(np.uint64),array(np.int32),array(np.float64)
    fn.argtypes=[ct.c_int]*4+[ct.c_double,u,u,i,i,d,d,array(np.uint32),u,d]
    fn.restype=ct.c_int
    return fn


def pairs(n):
    if not 4<=n<=11:
        raise ValueError("column count")
    return [(i,j) for j in range(n) for i in range(j)]


@lru_cache(None)
def masks(n):
    x=np.arange(1<<n,dtype=np.uint64)
    matrix=np.zeros(len(x),np.uint64)
    for i,(a,b) in enumerate(pairs(n)):
        matrix|=((x>>a)&(x>>b)&1)<<i
    matrix.setflags(write=False)
    return matrix


def schema(n,edges):
    if not 0<=edges<1<<len(pairs(n)):
        raise ValueError("edge mask")
    names=[f"c{i} INTEGER NOT NULL" for i in range(n)]
    clauses=[f"UNIQUE(c{i},c{j})" for k,(i,j) in enumerate(pairs(n)) if edges>>k&1]
    return "CREATE TABLE items("+", ".join(names+clauses)+")"


def sqlite_test(n,edges,probes):
    """A fresh second insertion on every probe. Never execute generated source."""
    db=sqlite3.connect(":memory:")
    try:
        db.execute(schema(n,int(edges)))
        insert="INSERT INTO items VALUES("+",".join(["?"]*n)+")"
        db.execute(insert,[0]*n)
        answers=[]
        for row in probes:
            db.execute("SAVEPOINT probe")
            try:
                db.execute(insert,[1-(int(row)>>i&1) for i in range(n)])
            except sqlite3.IntegrityError:
                answers.append(True)
            else:
                answers.append(False)
            db.execute("ROLLBACK TO probe")
            db.execute("RELEASE probe")
        return np.array(answers)
    finally:
        db.close()


def rule(width=0,**kw):
    coef=np.zeros(D+width)
    for key,v in kw.items():
        coef[CUES.index(key)]=v
    return coef


def array(values,shape):
    a=np.ascontiguousarray(values,np.float64)
    if a.shape!=shape or not np.isfinite(a).all() or abs(a).max()>1e8:
        raise ValueError("rule coefficients")
    return a


def terms(programs):
    if len(programs)>128 or any(len(p)!=2 for p in programs):
        raise ValueError("products")
    return np.array([[CUES.index(k) for k in p] for p in programs],np.int32).reshape(-1,2)


def tasks(key,n,k,b):
    """Uniform k-edge schema. k is not disclosed to the student."""
    e=len(pairs(n))
    if not 1<=k<=e:
        raise ValueError("index count")
    rng=np.random.default_rng(seed("unique-task",key,n,k))
    ix=np.argpartition(rng.random((b,e)),k-1,axis=1)[:,:k]
    return (np.uint64(1)<<ix.astype(np.uint64)).sum(1)


def tape(key,b):
    return np.random.default_rng(seed("unique-offers",key)).bit_generator.random_raw(b)


@dataclass(frozen=True)
class Trace:
    probes: np.ndarray
    answer: np.ndarray
    known: np.ndarray
    open: np.ndarray
    calls: np.ndarray
    chosen: np.ndarray
    features: np.ndarray
    offers: np.ndarray

    def audit(self,n,truth):
        rows=self.probes&((1<<n)-1)
        sets=masks(n)[rows]
        collisions=self.probes>>n
        expected=(truth[:,None]&sets)!=0
        fit=((self.answer[:,None]&sets)!=0)==collisions
        if (not np.array_equal(collisions,expected) or not fit.all() or
                not np.array_equal(rows!=0,np.arange(rows.shape[1])<self.calls[:,None]) or
                (self.known&~truth).any() or (truth&~(self.known|self.open)).any()):
            raise ArithmeticError("SQL replay")
        return self.answer==truth


def run(n,truth,noise,horizon,before,after=None,products=(),edits=None,rate=.1):
    e=len(pairs(n))
    b=len(truth)
    if (not 1<=b<=200000 or truth.shape!=(b,) or noise.shape!=(b,) or
            truth.dtype!=np.uint64 or noise.dtype!=np.uint64 or truth.max()>=1<<e or
            type(horizon) is not int or not 1<=horizon<=CAP or not 0<rate<1):
        raise ValueError("laboratory shape")
    if edits is None:
        edits=np.tile([horizon,-1],(b,1))
    if (edits.shape!=(b,2) or edits.dtype.kind not in "iu" or
            (edits<[0,-1]).any() or (edits>[horizon,OFFERS-1]).any()):
        raise ValueError("intervention")
    w=len(products)
    idx=terms(products)
    first=array(before,(D+w,))
    second=first if after is None else array(after,(D+w,))
    probes=np.zeros((b,horizon),np.uint32)
    record=np.zeros((b,5),np.uint64)
    menu=np.zeros((b,OFFERS,D+1))
    code=native()(n,b,horizon,w,rate,np.ascontiguousarray(truth),np.ascontiguousarray(noise),
                  np.ascontiguousarray(edits,np.int32),idx,first,second,probes,record,menu)
    if code:
        raise ArithmeticError(f"invalid probe or deduction {code}")
    return Trace(probes,*record[:,:4].T,record[:,4].astype(int)-1,
                 menu[:,:,:D],menu[:,:,D].astype(np.int32))
