"""Fixed-size public laboratory. No client data enters discovery."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE, seed
from . import network as net, relations as rel

CUES = "ABCDEFGHIJKLMNOP"
RULES = ("easy","greedy","path","share","fitted")
K = 6
D = len(CUES)


@lru_cache(None)
def kernel():
    with tempfile.TemporaryDirectory() as root:
        lib = Path(root)/"acquire.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared",str(HERE/"acquire.cpp"),
                        "-o",str(lib)],check=True)
        fn = ct.CDLL(str(lib)).acquire
    def arg(t):
        return np.ctypeslib.ndpointer(dtype=t,flags=("C_CONTIGUOUS","ALIGNED"))
    i,d,u = arg(np.int16),arg(np.float64),arg(np.uint8)
    fn.argtypes = [ct.c_int]*4+[i,i,d,d,u,i,d,i,i,d]
    fn.restype = None
    return fn


def indices(terms):
    if any(len(t)!=2 or any(c not in CUES for c in t) for t in terms):
        raise ValueError("expected interactions")
    return np.array([[CUES.index(c) for c in t] for t in terms],np.int16).reshape(-1,2)


@dataclass(frozen=True)
class Lab:
    graph: rel.Graphs
    s: np.ndarray
    r: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        n,e = self.graph.kind.shape
        if ((self.graph.nodes,self.graph.goals,e)!=(18,6,44) or not 1<=n<=100000
                or self.valid.shape!=(n,e) or self.valid.dtype!=bool or
                any(a.shape!=(8,) or not ((a>=0)&(a<=1)).all() for a in (self.s,self.r))):
            raise ValueError("laboratory layout")

    def run(self, policy, phases=None):
        terms = policy.get("terms",[])
        code = RULES.index(policy["rule"])
        weights = np.asarray(policy.get("weights",np.zeros(D+len(terms))),np.float64)
        if (len(terms)>128 or weights.shape!=(D+len(terms),) or not np.isfinite(weights).all()
                or (code==4 and "weights" not in policy)):
            raise ValueError("policy layout")
        n = len(self.valid)
        learn = phases is not None
        if learn:
            if (phases.shape!=(n,3) or phases.dtype.kind not in "iu" or (phases<0).any()
                    or (phases>=[10,4,32768]).any()):
                raise ValueError("training phase")
        else:
            phases = np.empty(0,np.int16)
        log = np.full((n,K if learn else 10),-1,np.int16)
        out = np.zeros((n,K,D+1) if learn else (n,6))
        def shorts(a):
            return np.ascontiguousarray(a,np.int16)
        kernel()(n,code,len(terms),int(learn),shorts(self.graph.endpoints),
                 shorts(self.graph.kind),np.ascontiguousarray(self.s,np.float64),
                 np.ascontiguousarray(self.r,np.float64),np.ascontiguousarray(self.valid,np.uint8),
                 indices(terms),np.ascontiguousarray(weights),shorts(phases),log,out)
        if not np.isfinite(out).all():
            raise ArithmeticError("nonfinite intervention")
        return log,out


def practice(key,n,s,r):
    graph = rel.graph(key,n)
    rng = np.random.default_rng(seed("trial",key))
    valid = rng.random((n,rel.EDGES))<s[graph.kind]
    return Lab(graph,s,r,valid)


def phases(key,n):
    rng = np.random.default_rng(seed("phases",key))
    return rng.integers([10,4,32768],size=(n,3),dtype=np.int16)


def design(features, terms):
    pairs = indices(terms)
    cross = features[...,pairs[:,0]]*features[...,pairs[:,1]]
    return np.concatenate([features,cross],axis=-1)


def fit(log,output,terms,penalty=4.):
    """Compare actions within an exercise. One-action states teach no preference."""
    mask = (log>=0)[...,None]
    data = np.concatenate([design(output[...,:D],terms),output[...,D:]],axis=2)
    mean = (data*mask).sum(1,keepdims=True)/mask.sum(1,keepdims=True).clip(1)
    rows = (data-mean)[mask[...,0]]
    x,y = rows[:,:-1],rows[:,-1]
    weights = np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]),x.T@y)
    return dict(rule="fitted",terms=list(terms),weights=weights.tolist())


def assemble(graph, receipts, log):
    """Reconstruct each solver by replaying only its own experiments."""
    n,e = graph.kind.shape
    if (receipts.shape!=(n,e,net.SITES) or log.shape!=(n,10) or log.dtype.kind!="i"
            or (log< -1).any() or (log>=e).any()):
        raise ValueError("replay shape")
    known = np.zeros((n,graph.nodes),bool)
    known[:,0] = True
    words = np.zeros((n,graph.nodes,net.SITES),np.int16)
    used = np.zeros((n,e),bool)
    for i,row in enumerate(log):
        for j in row:
            if j<0:
                a,b = graph.endpoints[i].T
                if ((known[i,a]!=known[i,b])&~used[i]).any():
                    raise ArithmeticError("early stop")
                continue
            a,b = graph.endpoints[i,j]
            if used[i,j] or known[i,a]==known[i,b]:
                raise ArithmeticError("illegal measurement")
            if known[i,b]:
                a,b = b,a
            used[i,j] = True
            msg = receipts[i,j]
            if (msg==-1).all():
                continue
            if not ((msg>=0)&(msg<net.OPTIONS)).all():
                raise ArithmeticError("bad signal")
            words[i,b] = words[i,a]^msg
            known[i,b] = True
    return words[:,1:7],known[:,1:7],used
