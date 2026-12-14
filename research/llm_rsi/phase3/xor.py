"""Public straight-line XOR synthesis. A solution is a program on n registers."""

import ctypes as ct
from functools import lru_cache
from math import comb
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE,seed

CUES="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
D=len(CUES)


def identity(n):
    if not 2<=n<=32:
        raise ValueError("register count")
    return np.left_shift(np.uint32(1),np.arange(n,dtype=np.uint32))


def step(x,ids):
    """Apply one left or right reduction per row, in place."""
    b,n=x.shape
    side,k=divmod(np.asarray(ids),2*n)
    i=k//2
    j=i+2*(k%2)-1
    if not ((side>=0)&(side<=1)&(j>=0)&(j<n)).all():
        raise ValueError("missing gate")
    a=np.arange(b)
    x[a,i]^=np.where(side==0,x[a,j],0)
    x^=np.where(side[:,None],((x>>j[:,None])&1)<<i[:,None],0).astype(np.uint32)


def tight(key,n,t,b,history=False,dual=True):
    """Construct certified optimal tasks. A solver gets only the last matrix."""
    if not 1<=t<=n*(n-1):
        raise ValueError("gate count")
    x=np.tile(identity(n),(b,1))
    rng=np.random.default_rng(seed("xor-tight",key,n,t))
    path=[]
    for _ in range(t):
        g=inspect(x)[1][:,:2*n*(1+int(dual))]
        up=g<0
        if not up.any(1).all():
            raise ArithmeticError("growth stuck")
        ids=np.where(up,rng.random(up.shape),-1).argmax(1)
        if history:
            path.append(ids)
        step(x,ids)
    if not (inspect(x)[0]==t).all():
        raise ArithmeticError("cost mismatch")
    return (x,np.stack(path[::-1],1)) if history else x


def program(n,moves):
    left,right=[],[]
    for m in moves:
        side,k=divmod(int(m),2*n)
        i=k//2
        j=i+2*(k%2)-1
        if side==0:
            left.append((i,j))
        elif side==1:
            right.append((j,i))
        else:
            raise ValueError("move index")
    return right+left[::-1]


def check(target,cap,word):
    """Apply instructions to symbolic inputs. Every output bit is a row of coefficients."""
    n=len(target)
    if len(word)>cap:
        return False
    rows=[1<<i for i in range(n)]
    for i,j in word:
        if not (0<=i<n and 0<=j<n and abs(i-j)==1):
            return False
        rows[i]^=rows[j]
    return rows==list(map(int,target))


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"xor.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(HERE/"xor.cpp"),"-o",str(path)],check=True)
        lib=ct.CDLL(str(path))
        fn=lib.synth
    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))
    i=array(np.int32)
    fn.argtypes=[ct.c_int]*3+[array(np.uint32),array(np.uint64),array(float),i,i]
    fn.restype=ct.c_int
    lib.inspect.argtypes=[ct.c_int]*2+[array(np.uint32),i,ct.c_void_p]
    lib.inspect.restype=ct.c_int
    return lib


def rule(**weights):
    w=np.zeros(D)
    for k,v in weights.items():
        w[CUES.index(k)]=v
    return w


def matrices(x):
    x=np.asarray(x)
    b,n=x.shape
    identity(n)
    if not b or x.dtype.kind not in "iu" or x.min()<0 or x.max()>=1<<n:
        raise ValueError("matrix bits")
    return np.ascontiguousarray(x,np.uint32)


def inspect(x,features=False):
    x=matrices(x)
    b,n=x.shape
    out=np.empty((b,1+4*n),np.int32)
    cues=np.zeros((b,4*n,D)) if features else None
    if native().inspect(n,b,x,out,cues.ctypes.data if features else None):
        raise ValueError("singular matrix")
    return out[:,0],out[:,1:],cues


def solve(x,keys,w,cap):
    x=matrices(x)
    b,n=x.shape
    keys=np.ascontiguousarray(keys,dtype=np.uint64)
    w=np.ascontiguousarray(w,dtype=float)
    if keys.shape!=(b,) or w.shape!=(D,) or not np.isfinite(w).all() or abs(w).max()>1e5:
        raise ValueError("policy or tape")
    if not 1<=cap<=n*(n-1):
        raise ValueError("dimensions")
    p=np.full((b,cap),-1,np.int32)
    t=np.empty(b,np.int32)
    bad=native().synth(n,b,cap,x,keys,w,p,t)
    if bad:
        raise ValueError(f"singular matrix {bad-1}")
    return t,p


def rates(success):
    tries=success.shape[1]
    if tries<16:
        raise ValueError("attempt count")
    missed=tries-success.sum(1)
    return np.array([1-np.mean([comb(m,k) for m in missed])/comb(tries,k)
                     for k in (1,4,16)])
