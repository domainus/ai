"""Develop a test curriculum for an unrevealed request."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import stream_posterior as s
from .domain import HERE,seed

ROUNDS=6
DEPTHS="RFHPCMT"
PATTERNS="UJDBLS"
CUES="ABCDEFGHIJKLMNOP"


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"school.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(HERE/"stream_school.cpp"),"-o",str(path)],check=True)
        lib=ct.CDLL(str(path))
        def array(dtype):
            return np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))
        i=array(np.int32)
        lib.teach.argtypes=[ct.c_int]*3+[array(np.uint32),array(np.uint64),i,array(float),
                                       array(np.int64),i]
        lib.teach.restype=ct.c_int
    return lib


def compile_book(book):
    if isinstance(book,str):
        book=[book[i:i+2] for i in range(0,len(book),2)] if len(book)==2*ROUNDS else []
    if len(book)!=ROUNDS:
        raise ValueError("program size")
    prog=np.zeros((ROUNDS,2),np.int32)
    w=np.zeros((ROUNDS,2,len(CUES)))
    for r,item in enumerate(book):
        if isinstance(item,str):
            a,b=item
            prog[r]=[DEPTHS.index(a),PATTERNS.index(b)]
        elif isinstance(item,int) and 0<=item<12:
            prog[r,0]=-2-item
        elif isinstance(item,tuple):
            n,a,b=item
            if type(n)!=int or not 1<=n<=12 or np.shape([a,b])!=(2,len(CUES)):
                raise ValueError("shortlist")
            prog[r]=[-1,n]
            w[r]=[a,b]
        else:
            if np.shape(item)!=(len(CUES),) or not np.isfinite(item).all():
                raise ValueError("score")
            prog[r]=[-1,1]
            w[r,0]=item
    if not np.isfinite(w).all():
        raise ValueError("weights")
    return prog,w


def score(**terms):
    w=np.zeros(len(CUES))
    for k,v in terms.items():
        w[CUES.index(k)]=v
    return w


def study(room,key,tries,book,limit=None,workers=4):
    d=len(room[0][0])
    cap=4*d if limit is None else limit
    n=len(room)*tries
    if not (1<=tries<=128 and 1<=cap<=4096 and 1<=n*cap*(ROUNDS+s.K)<2**30):
        raise ValueError("budget")
    programs,rules=compile_book(book)
    raw,_=s.tasks(room)
    dev=raw.repeat(tries,0)
    lib=native()
    keys=np.random.default_rng(seed("school",key,d)).bit_generator.random_raw((n,ROUNDS+2))
    data=np.empty((n,ROUNDS*3+1+4*s.K),np.int64)
    tapes=np.full((n,ROUNDS+s.K,cap),-1,np.int32)
    def work(a):
        sl=slice(a[0],a[-1]+1)
        e=lib.teach(len(a),d,cap,dev[sl],keys[sl],programs,rules,data[sl],tapes[sl])
        if e:
            raise ArithmeticError(f"campaign {e}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work,np.array_split(np.arange(n),min(n,2*workers))))
    return data.reshape(-1,tries,data.shape[-1]),tapes.reshape(-1,tries,ROUNDS+s.K,cap)


def check(room,data,tapes):
    for (codes,_),batch,rows in zip(room,data,tapes,strict=True):
        for row,words in zip(batch,rows,strict=True):
            lengths,possible,pred,ok=row[-4*s.K:].reshape(4,s.K)
            if not ((lengths>=1).all() and row[3*ROUNDS]>=1 and
                    np.array_equal(possible,lengths<=words.shape[1])
                    and np.isin([pred,ok],[0,1]).all()):
                raise ValueError("return")
            if ((words[:ROUNDS]<0)|(words[:ROUNDS]>=s.K)).any():
                raise ValueError("invalid probe")
            for g,(length,tape) in enumerate(zip(lengths,words[ROUNDS:],strict=True)):
                if (tape[length:]!=-1).any():
                    raise ValueError("padding")
                if (s.t.first(codes,tape[:length].tolist())==g)!=ok[g]:
                    raise ArithmeticError("packed check")
