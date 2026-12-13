"""Use failed-subtree explanations in search and collect public training traces."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(1)
def engine():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"explain.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(lib)], check=True)
        f = ct.CDLL(str(lib)).explain
        vec = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        table = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
        f.argtypes = [ct.c_int, ct.c_int, table, ct.c_int, ct.c_int, vec, vec, vec, vec, vec, vec]
        f.restype = ct.c_int
        return f


def search(world, orders, modes, fuel):
    n, other, width = world.rows.shape
    p, m = np.asarray(orders), np.asarray(modes)
    if (n != other or not 2 <= n <= 32 or not 2 <= width <= 64
            or p.ndim != 2 or not len(p) or p.shape[1] != n or p.size >= 2**27
            or p.dtype.kind not in "iu" or not np.all(np.sort(p, axis=1) == np.arange(n))
            or m.shape != (len(p),) or m.dtype.kind not in "iu" or m.max() >= 24 or m.min() < 0
            or type(fuel) is not int or not 0 < fuel <= 100000):
        raise ValueError("search parameters")
    ranks = np.ascontiguousarray(p.argsort(axis=1), dtype=np.int32)
    images = np.full_like(ranks, -1)
    traces = np.zeros_like(ranks)
    hits = np.zeros(len(p), np.int32)
    events = np.zeros((len(p), n, 8), np.int32)
    code = engine()(n, width, world.rows, fuel, len(p), ranks, np.ascontiguousarray(m, dtype=np.int32),
                    images, traces, hits, events)
    if code != 0:
        raise ArithmeticError("invalid cover")
    for j in np.flatnonzero(hits):
        world.verify(images[j].tolist())
    return hits, traces, images, events
