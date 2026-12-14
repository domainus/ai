"""Exact local response of terminal gate count to a pair of compiler edits."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import rewrite as r


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as folder:
        file=Path(folder)/"toggle.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared",
                        str(r.HERE/"toggle.cpp"),"-o",str(file)],check=True)
        lib=ct.CDLL(str(file))
    a=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
    i=ct.c_int
    counts=np.ctypeslib.ndpointer(np.int64,flags="C_CONTIGUOUS")
    lib.toggle.argtypes=[i,i,i,a,i,a,i,i,a,counts,counts,counts,counts]
    lib.toggle.restype=i
    lib.ballots.argtypes=[i,i,i,a,i,i,a,i,i,a,counts]
    lib.ballots.restype=i
    return lib


@dataclass
class Effects:
    one:np.ndarray
    two:np.ndarray
    opened:np.ndarray
    work:np.ndarray

    def joint(self):
        gain=self.one[:,None]+self.one+self.two
        np.fill_diagonal(gain,self.one)
        return gain


def inputs(g,starter,options,words):
    m=r.alphabet(g)
    d=len(options)
    rules=tuple(starter)+tuple(options)
    if not 1<=d<=2048 or not words or len({u for u,v in rules})!=len(rules):
        raise ValueError("distinct patterns and a bounded menu required")
    for pair in rules:
        r.check(g,pair)
    if any(type(w) is not bytes or max(w,default=0)>=m*31 for w in words):
        raise ValueError("invalid input")
    width=max(1,max(map(len,words)))
    if width>4096 or len(words)*width>=2**31:
        raise ValueError("batch size")
    table=r.pack([bytes([len(w)])+w for item in rules for w in item])
    batch=r.pack([w.ljust(width,b"\xff") for w in words])
    return m,len(rules),table.shape[1],table,len(starter),len(words),width,batch


def ballots(g,starter,options,masks,words):
    masks=np.asarray(masks)
    if (masks.ndim!=2 or masks.shape[1]!=len(options) or masks.dtype!=np.bool_ or
            not len(masks) or len(masks)*max(len(words),len(options))>=2**31):
        raise ValueError("nonempty ballot by rule")
    m,r,k,table,b,n,width,batch=inputs(g,starter,options,words)
    out=np.empty((len(masks),n),np.int64)
    if native().ballots(m,r,k,table,b,len(masks),np.ascontiguousarray(masks,"u1"),
                        n,width,batch,out):
        raise ArithmeticError("rewrite limit")
    return out


def measure(g,starter,options,mask,words):
    d=len(options)
    if mask.shape!=(d,) or mask.dtype!=np.bool_:
        raise ValueError("one switch per rule")
    m,r,k,table,b,n,width,batch=inputs(g,starter,options,words)
    result=Effects(np.zeros(d,np.int64),np.zeros((d,d),np.int64),
                   np.zeros((d,d),np.int64),np.zeros(7,np.int64))
    if native().toggle(m,r,k,table,b,np.ascontiguousarray(mask,"u1"),
                       n,width,batch,result.one,result.two,result.opened,result.work):
        raise ArithmeticError("rewrite limit")
    return result
