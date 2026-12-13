"""Provision workers under a tight uniform capacity constraint. Public only."""
import ctypes as ct
from functools import lru_cache
import subprocess
import tempfile

import numpy as np

from .domain import HERE


@lru_cache(1)
def kernel():
    with tempfile.TemporaryDirectory() as root:
        lib = root+"/crew.so"
        subprocess.run(["c++", "-std=c++17", "-fPIC", "-O3", "-shared",
                        str(HERE/"crew.cpp"), "-o", lib], check=True)
        run = ct.CDLL(lib).crews
    run.argtypes = [ct.c_int]*4+[ct.c_void_p]*2+[ct.c_int]*2+[ct.c_void_p]*4
    run.restype = ct.c_int
    return run


def rows_of(matrix):
    if matrix.ndim != 2 or matrix.dtype != bool or not 1 <= len(matrix) <= 8192:
        raise ValueError("expected nonempty Boolean table")
    n = matrix.shape[1]
    count = matrix.sum(1)
    r = int(count[0])
    if not 2 <= r <= 6 or not r <= n <= 512 or n % r or not (count == r).all():
        raise ValueError("expected uniform integer capacity")
    return np.ascontiguousarray(np.nonzero(matrix)[1].reshape(len(matrix), r), np.int32)


def attempt(matrix, keys, turns, extra=0, log_prior=None, *, record=False):
    """Independent checker sees the original matrix and returned rows only."""
    rows = rows_of(matrix)
    m, r = rows.shape
    n = matrix.shape[1]
    b = n//r
    keys = np.ascontiguousarray(keys, np.uint64)
    if (keys.ndim != 1 or not 1 <= len(keys) <= 65536 or
            type(extra) is not int or not 0 <= extra <= 100000-b or
            type(turns) is not int or not -2 <= turns <= 16):
        raise ValueError("invalid run")
    out = np.full((len(keys), b), -1, np.int32)
    meta = np.zeros((len(keys), 4), np.int32)
    if log_prior is None:
        log_prior = np.zeros(m)
    if np.shape(log_prior) != (m,) or not np.isfinite(log_prior).all():
        raise ValueError("invalid prior")
    prior = np.ascontiguousarray(np.exp(np.clip(log_prior, -6., 6.)), np.float64)
    log = np.empty((b+extra, 3), np.int32) if record else None
    if kernel()(n, m, r, len(keys), rows.ctypes.data, prior.ctypes.data, turns, b+extra,
                keys.ctypes.data, out.ctypes.data, meta.ctypes.data,
                log.ctypes.data if record else None):
        raise ValueError("bad kernel arguments")
    claimed = meta[:, 0].astype(bool)
    w = out[claimed]
    if (np.any(w < 0) or np.any(w >= m) or not matrix[w].any(1).all()
            or np.any(meta[:, 1] > b+extra)):
        raise ArithmeticError("invalid assignment or budget")
    out[~claimed] = -1
    if record:
        return out, meta, log[:meta[0, 1]]
    return out, meta
