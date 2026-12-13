"""Public network experiments. A probe releases a solved relation or an erasure."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE, seed

DENSITY = np.array([.42,.46,.50,.53,.56,.59,.62,.65])
SITES, OPTIONS = 12, 16
LIMIT = 256


@lru_cache(None)
def kernel():
    with tempfile.TemporaryDirectory() as root:
        lib = Path(root)/"network.so"
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared",str(HERE/"network.cpp"),
                        "-o",str(lib)],check=True)
        fn = ct.CDLL(str(lib)).network
    ints = np.ctypeslib.ndpointer(dtype=np.int32,flags=("C_CONTIGUOUS","ALIGNED"))
    masks = np.ctypeslib.ndpointer(dtype=np.uint64,flags=("C_CONTIGUOUS","ALIGNED"))
    fn.argtypes = [ct.c_int]*5+[masks]+[ints]*4
    fn.restype = ct.c_int
    return fn


def draw(rng, preferred, width, density):
    """Pack a symmetric graph as neighbor masks, one per destination site."""
    n,k = preferred.shape
    if (not (0<n and 2<=k<=24 and 2<=width<=64) or preferred.dtype.kind not in "iu"
            or (preferred<0).any() or (preferred>=width).any()):
        raise ValueError("network dimensions")
    # Draw a single off-diagonal rectangle per unordered site pair.
    a,b = np.triu_indices(k,1)
    x = rng.random((n,len(a),width,width),dtype=np.float32)<np.broadcast_to(
        density,(n,))[:,None,None,None]
    x[np.arange(n)[:,None],np.arange(len(a)),preferred[:,a],preferred[:,b]] = True

    def pack(block):
        raw = np.packbits(block,axis=-1,bitorder="little")
        fill = np.zeros((*raw.shape[:-1],8),np.uint8)
        fill[...,:raw.shape[-1]] = raw
        return fill.view("<u8")[...,0]
    mask = np.zeros((n,k,width,k),np.uint64)
    mask[:,a,:,b] = pack(x).transpose(1,0,2)
    mask[:,b,:,a] = pack(x.swapaxes(-1,-2)).transpose(1,0,2)
    return mask


def approved(masks, assignments):
    """Check all site pairs at once, outside DFS. Negative indices never wrap."""
    n,k,m,_ = masks.shape
    if (assignments.ndim!=3 or assignments.shape[::2]!=(n,k) or
            assignments.dtype.kind not in "iu"):
        raise ValueError("certificate shape")
    good = ((assignments>=0)&(assignments<m)).all(-1)
    x = assignments.clip(0,m-1)
    a,b = np.triu_indices(k,1)
    rows = masks[np.arange(n)[:,None,None],a,x[...,a],b]
    return good & ((rows >> x[...,b].astype(np.uint64))&1).all(-1)


def solve(masks, order, priority, budget=LIMIT):
    """Take the smallest domain among sites in the first priority group."""
    n,k,m,r = masks.shape
    if (order.ndim!=4 or order.shape[0]!=n or order.shape[2:]!=(k,m) or r!=k or
            not 1<=budget<=10**7 or order.dtype.kind not in "iu" or
            priority.shape!=order.shape[:-1] or priority.dtype.kind not in "iu" or
            (priority<0).any() or (priority>100).any() or
            not (np.sort(order,axis=-1)==np.arange(m)).all()):
        raise ValueError("search contract")
    used = np.empty(order.shape[:2],np.int32)
    choices = np.empty(priority.shape,np.int32)
    if kernel()(n,k,m,order.shape[1],budget,masks,np.ascontiguousarray(order,np.int32),
                np.ascontiguousarray(priority,np.int32),choices,used):
        raise ValueError("search shape")
    success = approved(masks,choices)
    # A failed search must clear the entire row, including the first hit flag.
    if (not np.array_equal(success,(choices!=-1).any(-1)) or
            not ((used>=1)&(used<=budget)).all()):
        raise ArithmeticError("certificate or budget mismatch")
    return choices,used


def receipts(key, kinds, batch=128):
    """Sample fresh independently masked relations. Expose errors only to the simulator."""
    if kinds.ndim!=1 or kinds.dtype.kind not in "iu" or (kinds<0).any() or (kinds>=len(DENSITY)).any():
        raise ValueError("probe types")
    rng = np.random.default_rng(seed(key,"network-probes"))
    noise = np.full((len(kinds),SITES),-1,np.int16)
    steps = np.empty(len(kinds),np.int32)
    for i in range(0,len(kinds),batch):
        sl = slice(i,i+batch)
        size = len(kinds[sl])
        point = rng.integers(OPTIONS,size=(size,SITES),dtype=np.int16)
        masks = draw(rng,point,OPTIONS,DENSITY[kinds[sl]])
        order = np.broadcast_to(np.arange(OPTIONS),(size,1,SITES,OPTIONS))
        path,work = solve(masks,order,np.zeros((size,1,SITES),np.int32))
        noise[sl] = np.where(path[:,0]<0,-1,path[:,0]^point)
        steps[sl] = work[:,0]
    return noise,steps


def signs(words):
    if (words.dtype.kind not in "iu" or words.shape[-1]!=SITES
            or (words<0).any() or (words>=OPTIONS).any()):
        raise ValueError("bad calibration")
    bits = np.unpackbits(words.astype(np.uint8),axis=-1,bitorder="little",count=None)
    return 1.-2.*bits.reshape(*words.shape,8)[...,:4].reshape(*words.shape[:-1],4*SITES)
