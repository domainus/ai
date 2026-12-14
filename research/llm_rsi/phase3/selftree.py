"""Public decision program synthesis with a strict bound on expanded states."""

import ctypes as ct
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE,seed


BASE=("entropy","gini","errors","balance","worst","worst_gini","worst_errors","peel",
      "pair","gini2","errors2","hard2","hard_gini2","hard_errors2","spread","square",
      "fit","fit_min","weak","weak_min","count","count_min","soft","soft_min",
      "max","max_min","pure","near","small","open","fraction","twin")


@cache
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"trees.so"
        subprocess.run(["c++","-O3","-std=c++17","-shared","-fPIC","-ffp-contract=off",
                        str(HERE/"selftree.cpp"),"-o",str(path)],check=True)
        lib=ct.CDLL(str(path))
        def array(dtype):
            return np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))
        i,u=ct.c_int,ct.c_uint64
        a=array(np.uint64)
        lib.synthesize.argtypes=[i,a,u,u,i,i,i,i,i,a,array(np.int32),array(np.int64),
                                  array(np.int32),array(np.int32),i,i,ct.c_double,i]
        lib.features.argtypes=[i,a,u,u,array(np.float64)]
        lib.synthesize.restype=lib.features.restype=None
        return lib


def pack(x):
    out=np.zeros((len(x),8),np.uint8)
    raw=np.packbits(x,axis=-1,bitorder="little")
    out[:,:raw.shape[1]]=raw
    return out.view("<u8").ravel().astype(np.uint64,copy=False)


@dataclass
class Forest:
    tests: np.ndarray
    codes: np.ndarray
    base: str="hard_gini2"
    gain: float=.5

    def __post_init__(self):
        if self.base not in BASE or not np.isfinite(self.gain):
            raise ValueError("unknown tiebreak")
        self.tests=np.array(self.tests,dtype=np.int32,copy=True,order="C")
        self.codes=np.array(self.codes,dtype=np.int32,copy=True,order="C")
        self.tests.flags.writeable=self.codes.flags.writeable=False
        if (self.tests.ndim!=2 or self.tests.shape[1]!=5
            or not np.isin(self.tests[:,0],np.arange(9)).all()
            or not np.isin(self.tests[:,1:4],np.arange(len(BASE))).all()):
            raise ValueError("unknown feature")
        if self.codes.ndim!=2:
            raise ValueError("program matrix")
        n,l=self.codes.shape
        if l<1 or l>2047 or (l+1)&l or not 1<=n<=2048:
            raise ValueError("program size")
        active=np.ones((n,1),bool)
        while active.size:
            j=active.shape[1]
            v=self.codes[:,j-1:2*j-1]
            live=v[active]
            if ((live< -2)|(live>=len(self.tests))).any():
                raise ValueError("invalid program node")
            if 2*j>l:
                if (live>=0).any():
                    raise ValueError("unterminated program")
                break
            active=np.repeat(active&(v>=0),2,axis=1)


@dataclass
class Task:
    x: np.ndarray
    y: np.ndarray
    depth: int

    def __post_init__(self):
        h,w=self.x.shape
        if not (1<=h<=64 and 1<=w<=1024 and self.y.shape==(h,) and 0<=self.depth<=10):
            raise ValueError("unsupported program size")
        if not (np.isin(self.x,[0,1]).all() and np.isin(self.y,[0,1]).all()):
            raise ValueError("binary rows required")
        self.cols=pack(self.x.T)
        self.target=int(pack(self.y[None])[0])
        self.rows=2**h-1

    def check(self,code):
        if len(code)!=(2<<self.depth)-1:
            return False
        def verify(i,rows):
            if code[i] in (-1,-2):
                return (self.y[rows]==-1-code[i]).all()
            if 2*i+2>=len(code) or not 0<=code[i]<len(self.cols):
                return False
            f=self.x[:,code[i]]
            return all(verify(2*i+1+b,rows&(f==b)) for b in (0,1))
        return bool(verify(0,np.ones(len(self.x),bool)))

    def cues(self):
        out=np.empty((len(self.cols),len(BASE)))
        native().features(len(self.cols),self.cols,self.rows,self.target,out)
        return out

    def run(self,keys,rule,limit,*,root=-1,retry=False,check=True):
        if not 0<=limit<=10**6 or not -1<=root<len(self.cols):
            raise ValueError("limit or root")
        if isinstance(rule,Forest):
            k=BASE.index(rule.base)
            tests,codes=rule.tests,rule.codes
        else:
            k=BASE.index(rule) if rule!="random" else -1
            tests=codes=np.empty((0,0),np.int32)
        keys=np.ascontiguousarray(keys,np.uint64).reshape(-1)
        trees=np.full((len(keys),(2<<self.depth)-1),-3,np.int32)
        counts=np.empty((len(keys),5),np.int64)
        native().synthesize(len(self.cols),self.cols,self.rows,self.target,
                            self.depth,limit,k,root,len(keys),keys,trees,counts,
                            tests,codes,*codes.shape,rule.gain if isinstance(rule,Forest) else 0,int(retry))
        if check:
            for tree in trees[counts[:,0]==1]:
                if not self.check(tree):
                    raise ArithmeticError("invalid decision program")
        return trees,counts


def example(key,n,w,d,family="full"):
    """A partial specification sampled from a random bounded-depth program."""
    rng=np.random.default_rng(seed("selftree",key,n,w,d,family))
    x=rng.integers(2,size=(n,w),dtype=np.uint8)
    y=np.zeros(n,np.uint8)
    def assign(rows,left,available):
        j=rng.choice(available)
        other=available[available!=j]
        if left==1:
            y[rows]=x[rows,j]^rng.integers(2)
            return
        for b in (0,1):
            group=rows&(x[:,j]==b)
            if family=="short" and rng.random()<.18:
                y[group]=rng.integers(2)
            else:
                assign(group,left-1,other)
    assign(np.ones(n,bool),d,np.arange(w))
    return Task(x,y,d)
