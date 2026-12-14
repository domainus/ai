"""Batched exact-cover searches on open boards. Every returned artifact is replayed."""

import ctypes as ct
from functools import cache
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from . import pocket as p
from .domain import HERE

FIELDS=("hit","nodes","attempts","scans","updates","reads","matched",
        "components","reused","mined","linked","stopped")
SIDE=2+3*p.CAP
FORMS=np.array(p.FORMS,np.int32)


@cache
def native():
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/"cover.so"
        subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC",
                        str(HERE/"pocket.cpp"),"-o",str(target)],check=True)
        lib=ct.CDLL(str(target))
        def array(t):
            return np.ctypeslib.ndpointer(dtype=t,flags=("C_CONTIGUOUS","ALIGNED"))
        i=ct.c_int
        a,b=array(np.int32),array(np.int64)
        lib.cover.argtypes=[a,i,b,i,array(np.uint8),array(np.uint64),i,i,a,b,b,i,b]
        lib.cover.restype=None
        return lib


@cache
def accepted(record):
    if not p.check(record):
        raise ValueError("invalid local proof")
    return record


def encode(bank):
    # The pivot domain must be small enough to index every nonempty subset.
    rows=[]
    for slot,c in enumerate(bank):
        for variant in sorted(p.variants(accepted(c))):
            ordered=sorted(variant,key=lambda v:(v[:2]!=(0,0),v[2].bit_count(),v))
            if ordered[0][2].bit_count()>4:
                raise ValueError("root requires too many subsets")
            row=[len(c),slot]+[item for v in ordered for item in v]
            rows.append(row+[0]*(SIDE-len(row)))
    return np.array(rows,np.int64)


def decode(row):
    items=tuple(tuple(map(int,v)) for v in row[2:2+3*int(row[0])].reshape(-1,3))
    return accepted(p.canonical(items)),int(row[1])


def run(boards,keys,limit,bank=(),log=0,policy=0):
    if not (len(keys)==len(boards) and 0<limit<=10**6 and 0<=log<=limit):
        raise ValueError("work caps")
    if not 0<=policy<8:
        raise ValueError("invalid policy")
    if log and len(bank)>63:
        raise ValueError("dependency mask overflow")
    n=len(keys)
    rng=np.ascontiguousarray(keys,np.uint64).reshape(-1)
    if len(rng)!=n:
        raise ValueError("one key per board")
    x=np.zeros((n,256),np.uint8)
    for r,cells in enumerate(boards):
        if not cells or len(set(cells))!=len(cells) or len(cells)%4 or not all(0<=i<15 and 0<=j<16 for i,j in cells):
            raise ValueError("unsupported board")
        x[r,[i+16*j for i,j in cells]]=1
    book=encode(bank)
    words=np.full((n,60),-1,np.int32)
    rows=np.zeros((n,len(FIELDS)),np.int64)
    out=np.zeros((n,log,SIDE),np.int64)
    uses=np.zeros(len(bank),np.int64)
    kernel=native()
    start=perf_counter()
    kernel.cover(FORMS,len(book),book,n,x,rng,limit,policy,words,rows,out,log,uses)
    dt=perf_counter()-start
    proofs=[]
    for cells,w,row,data in zip(boards,words,rows,out):
        if row[0]==1 and not p.replay(cells,w[:len(cells)//4]):
            raise ArithmeticError("bad cover")
        proofs.extend(decode(z) for z in data[:int(row[9])])
    if uses.sum()!=rows[:,6].sum() or len(proofs)!=rows[:,9].sum():
        raise ArithmeticError("trace count mismatch")
    stats=dict(zip(FIELDS,map(int,rows.sum(0))))
    stats.update(hit=int((rows[:,0]==1).sum()),failed=int((rows[:,0]==0).sum()),
                 timeout=int((rows[:,0]<0).sum()))
    return dict(seconds=dt,stats=stats,
                uses=uses,counts=rows,proofs=proofs,solutions=words)
