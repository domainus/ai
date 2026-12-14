"""A dynamic upper bound and a policy when only nested group tests are allowed."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from math import comb,lcm
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import unique_orbit as o

u=o.u


@lru_cache(None)
def lib():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"value.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(u.HERE/"unique_value.cpp"),"-o",str(path)],check=True)
        obj=ct.CDLL(str(path))
    def vector(kind):
        return np.ctypeslib.ndpointer(dtype=kind,flags=("C_CONTIGUOUS","ALIGNED"))
    price,index=vector(np.int64),vector(np.uint8)
    edge,log=vector(np.uint64),vector(np.uint32)
    obj.counts.argtypes=[ct.c_int]*2+[price,index,price,index,price]
    obj.counts.restype=None
    obj.improve.argtypes=[ct.c_int]*2+[price,index,index,price]
    obj.improve.restype=None
    obj.deploy_size.argtypes=[ct.c_int]*5+[price,edge,edge,log,edge]
    obj.size_census.argtypes=[ct.c_int]*4+[ct.c_uint64,price,index,edge,edge]
    return obj


def pay(n):
    m=len(u.pairs(n))
    c=[comb(m,k) for k in range(3,7)]
    return (0,0,0,*(lcm(*c)//z for z in c))


def grid(n,t):
    cols=len(u.pairs(n))+1
    if type(t) is not int or not 1<=t<=24:
        raise ValueError("horizon")
    return (t+1,7,cols,cols)


@dataclass(frozen=True)
class Plan:
    n: int
    t: int
    weights: tuple
    value: np.ndarray
    choices: np.ndarray
    work: int

    @property
    def root(self):
        return int(self.value[-1,0,-1,0])

    def check(self,width,tie):
        if (type(width) is not int or not 0<=width<=16 or tie not in (0,1,2)
                or self.value.shape!=grid(self.n,self.t) or self.value.min()<0
                or self.value.max()>1<<60):
            raise ValueError("invalid action budget or value table")

    def run(self,truth,tape,width=0,tie=0):
        self.check(width,tie)
        b=o.sweep.d.arrays(self.n,truth,tape)
        log=np.zeros((b,self.t),np.uint32)
        rec=np.zeros((b,4),np.uint64)
        err=lib().deploy_size(self.n,b,self.t,tie,width,self.value,np.ascontiguousarray(truth),
                              np.ascontiguousarray(tape),log,rec)
        if err:
            raise ArithmeticError("nested tests")
        return u.Trace(log,*rec.T,None,None,None)

    def count(self,tape,width=0,tie=0):
        self.check(width,tie)
        tab=o.orbits(self.n)
        if type(tape) is not int or not 0<=tape<1<<64:
            raise ValueError("tape")
        hits=np.zeros(256,np.uint64)
        stats=np.zeros(2,np.uint64)
        err=lib().size_census(self.n,self.t,tie,width,tape,self.value,tab.labels,hits,stats)
        x=hits[1:len(tab.size)+1]
        if err or (x>tab.size).any() or x.sum()>1<<self.t:
            raise ArithmeticError("invalid tree")
        return x,stats


def solve(n,t,weights=None,policy="best"):
    dims=grid(n,t)
    if weights is None:
        weights=pay(n)
    if len(weights)!=7 or any(type(z) is not int or not 0<=z<=10**9 for z in weights):
        raise ValueError("one integer reward per output size from zero to six")
    old=np.zeros(dims,np.uint8)
    work=np.zeros(1,np.int64)
    values=np.zeros(dims,np.int64)
    if isinstance(policy,Plan):
        if policy.n!=n or policy.t!=t or policy.weights!=weights or policy.choices.shape!=dims:
            raise ValueError("incompatible parent")
        lib().improve(dims[2]-1,t,policy.value,policy.choices,old,work)
    elif policy=="start":
        lib().improve(dims[2]-1,t,values,np.zeros_like(old),old,work)
    elif policy!="best":
        raise ValueError("unknown policy")
    out=np.zeros_like(old)
    lib().counts(dims[2]-1,t,np.array(weights,np.int64),old,values,out,work)
    if np.any(values<0) or isinstance(policy,Plan) and np.any(values<policy.value):
        raise ArithmeticError("negative value or policy regression")
    return Plan(n,t,weights,values,out,int(work[0]))
