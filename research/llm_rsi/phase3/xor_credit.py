"""Credit a curriculum using complete verified attempts on fresh XOR targets."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import retry_credit as rc, xor as x


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as folder:
        binary=Path(folder)/"credit.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off",
                        str(x.HERE/"xor_credit.cpp"),"-o",str(binary)],check=True)
        fn=ct.CDLL(str(binary)).trace_score
    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))
    i,f=array(np.int32),array(float)
    fn.argtypes=[ct.c_int]*3+[array(np.uint32),array(np.uint64),f,i,i,f,ct.c_void_p]
    fn.restype=ct.c_int
    return fn


def trace(a,keys,w,cap,*,steps=False):
    """Also return the sum of chosen features minus the per-step softmax means."""
    a=x.matrices(a)
    b,n=a.shape
    keys=np.ascontiguousarray(keys,dtype=np.uint64)
    w=np.ascontiguousarray(w,dtype=float)
    if keys.shape!=(b,) or w.shape!=(x.D,) or not np.isfinite(w).all() or abs(w).max()>1e5:
        raise ValueError("policy or tape")
    if not 1<=cap<=n*(n-1):
        raise ValueError("cap")
    grad=np.zeros((b,cap,x.D) if steps else (b,x.D))
    stats=np.zeros((b,cap,4)) if steps else None
    path=np.full((b,cap),-1,np.int32)
    length=np.empty(b,np.int32)
    if native()(n,b,cap,a,keys,w,path,length,grad,stats.ctypes.data if steps else None):
        raise ValueError("singular matrix")
    if steps:
        # Count, chosen probability, entropy, collision probability per decision.
        return length,path,grad,stats
    return length,path,grad


def panel(key,n,h,b,k):
    rng=np.random.default_rng(x.seed("credit",key,n,h,b,k))
    a=x.tight(key,n,h,b)
    return a.repeat(k,0),rng.bit_generator.random_raw(b*k),h,k


def estimate(book,w,workers=8,retries=1):
    """Average task gradients. The k=1 case estimates covariance."""
    a,keys,h,k=book
    if k<2 or len(a)%k:
        raise ValueError("at least two attempts per task")
    native()
    def run(i):
        return trace(a[i],keys[i],w,h)
    with ThreadPoolExecutor(workers) as pool:
        result=list(pool.map(run,np.array_split(np.arange(len(a)),min(len(a),workers*2))))
    lengths,paths,score=(np.concatenate(rows) for rows in zip(*result))
    hit=(lengths==h).reshape(-1,k)
    centered=rc.weights(hit,retries)
    derivative=centered.ravel()@score/len(hit)
    return hit,derivative,paths
