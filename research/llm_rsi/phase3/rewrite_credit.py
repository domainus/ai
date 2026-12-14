"""Exact, signed credit for optional rewrites on the two actual reduction paths."""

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
        file=Path(folder)/"carryword.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared",
                        str(r.HERE/"carryword.cpp"),"-o",str(file)],check=True)
        fn=ct.CDLL(str(file)).credit
    a=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
    i=ct.c_int
    counts=np.ctypeslib.ndpointer(np.int64,flags="C_CONTIGUOUS")
    fn.argtypes=[i,i,i,a,i,i,i,i,a,counts,counts,counts]
    fn.restype=i
    return fn


@dataclass
class Credit:
    # Column indices 0 and 1 are the small and full paths, respectively.
    lengths:np.ndarray
    gain:np.ndarray
    events:np.ndarray
    replay_steps:np.ndarray
    replay_inputs:np.ndarray
    unseen:np.ndarray
    neutral:np.ndarray


def _paths(g,bank,words,options,first):
    rules=tuple(bank)+tuple(options)
    m=r.alphabet(g)
    if not bank or not words or not options or len({u for u,v in rules})!=len(rules):
        raise ValueError("nonempty inputs and distinct patterns required")
    for item in rules:
        r.check(g,item)
    if any(type(w) is not bytes or max(w,default=0)>=m*31 for w in words):
        raise ValueError("invalid input")
    width=max(1,max(map(len,words)))
    if width>4096 or len(words)*width>=2**31:
        raise ValueError("batch size")
    table=r.pack([bytes([len(w)])+w for item in rules for w in item])
    batch=r.pack([w.ljust(width,b"\xff") for w in words])
    events=np.zeros((2,len(options)),np.int64)
    gain=np.zeros_like(events)
    stats=np.zeros((len(words),10),np.int64)
    if native()(m,len(rules),table.shape[1],table,len(bank),len(words),width,
                first,batch,gain,events,stats):
        raise ArithmeticError("rewrite or telescoping failure")
    if np.any(gain[first:].sum(1)!=stats[:,0].sum()-stats[:,1].sum()):
        raise ArithmeticError("credit did not telescope")
    if first:
        return gain[1],events[1],stats[:,3]
    return Credit(stats[:,:2],gain,events,stats[:,2:4],stats[:,4:6],stats[:,6:8],stats[:,8:])


def measure(g,bank,words,options):
    return _paths(g,bank,words,options,0)


def backward(g,bank,words,options):
    """Full path only. Return signed gains, firing counts and rewrite work."""
    return _paths(g,bank,words,options,1)


def expose(g,bank,words,options,*,details=False):
    """Keep installing whatever could fire. This diagnostic has no slot limit."""
    days=[]
    while options:
        out,hits,_,_=r.profile(g,bank,words,options)
        mask=hits[len(bank):]>0
        if not mask.any():
            break
        new=tuple(x for x,on in zip(options,mask) if on)
        options=tuple(x for x,on in zip(options,mask) if not on)
        days.append(dict(length=sum(map(len,out)),new=len(new)))
        if details:
            days[-1]["rules"]=new
        bank=bank+new
    return days,r.reduce(g,bank,words)[0]
