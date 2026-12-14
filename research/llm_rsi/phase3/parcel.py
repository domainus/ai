"""Three warehouse retries. Only queued orders are visible to a search rule."""

import ctypes as ct
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import dock, gap, order as o, warehouse
from .domain import HERE, seed


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"parcel.so"
        subprocess.run(["c++","-std=c++17","-shared","-O3","-fPIC",str(HERE/"parcel.cpp"),
                        "-o",str(lib)],check=True)
        ops = ct.CDLL(str(lib))
    ops.parcel.argtypes = [ct.c_int]*3+[ct.c_void_p]*5
    ops.parcel.restype = ct.c_int
    ops.courier.argtypes = [ct.c_int]*2+[ct.c_void_p]*6
    ops.courier.restype = None
    return ops


@dataclass
class Tree:
    panel: o.Problems
    rows: np.ndarray
    features: np.ndarray
    words: np.ndarray

    def __post_init__(self):
        (self.parent,self.a,self.b,self.context,self.depth,self.hit,self.length,
         self.choices,self.queries,self.pruned) = self.rows.T
        self.n = self.panel.size
        self.edges = np.arange(self.n,len(self.rows))
        p = self.parent[self.edges]
        self.ends = np.r_[0,np.bincount(p,minlength=len(self.rows)).cumsum()].astype(np.int32)
        self.order = np.asarray(self.edges[np.argsort(p,kind="stable")],np.int32)
        self.job = np.arange(len(self.rows))
        self.remaining = np.where(self.hit,0,4)
        for d in (1,2,3):
            k = np.flatnonzero(self.depth==d)
            self.job[k] = self.job[self.parent[k]]
        for d in (3,2,1):
            k = np.flatnonzero(self.depth==d)
            np.minimum.at(self.remaining,self.parent[k],self.remaining[k]+1)

    def children(self, node):
        return self.order[self.ends[node]:self.ends[node+1]]

    def search(self, key, score, tries=16):
        z = np.ascontiguousarray(score,dtype=np.float64)
        if (z.shape != self.hit.shape or not np.isfinite(z).all()
                or not isinstance(tries,int) or not 0<tries<=64 or tries*self.n>2**21):
            raise ValueError("bad call")
        keys = np.random.default_rng(seed("courier",key)).bit_generator.random_raw((self.n,tries))
        path = np.full((self.n,tries,3),-1,np.int32)
        native().courier(self.n,tries,*(x.ctypes.data for x in
                         (keys,self.rows,self.ends,self.order,z,path)))
        return path

    def result(self, path):
        return (self.hit[path] & (path>=0)).any(-1)

    def verify(self):
        jobs = warehouse.unpack(self.panel.raw)
        seen = [set() for _ in jobs]
        total = np.bincount(self.parent[self.edges],minlength=len(self.rows))
        if not np.array_equal(total+self.pruned,self.queries):
            raise ArithmeticError("menu sizes")
        for i in np.flatnonzero(self.hit):
            u = self.job[i]
            job = jobs[u]
            word = self.words[i,:job.length].tobytes()
            if word not in seen[u]:
                job.prefix(word)
                seen[u].add(word)
            times = gap.times(job,word)
            for _ in range(self.depth[i]):
                if times[self.a[i]]>=times[self.b[i]]:
                    raise ArithmeticError("order violation")
                i = self.parent[i]
            if i!=u:
                raise ArithmeticError("wrong root")
        return sum(map(len,seen))


def grow(panel,strong=True):
    n = panel.size
    dock.check_raw(panel.raw)
    tapes = panel.tapes
    if (tapes.dtype!=np.uint64 or tapes.shape!=(n,) or not tapes.flags.c_contiguous
            or n>8192):
        raise ValueError("bad assignment")
    cap = 1<<20
    rows = np.empty((cap,10),np.int32)
    x = np.empty((cap,26),np.int32)
    x[:n] = 0
    words = np.zeros((cap,64),np.uint8)
    used = native().parcel(n,cap,strong,*(q.ctypes.data for q in
                           (panel.raw,tapes,rows,x,words)))
    if used<0:
        raise ArithmeticError("invalid assignment or tree cap")
    return Tree(panel,rows[:used].copy(),x[:used].copy(),words[:used].copy())
