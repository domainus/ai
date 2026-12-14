"""Enumerate all irredundant input type sets and one witness per set."""

from functools import cache
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import inflate as t

HERE = Path(__file__).parent


@cache
def native():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"inflate.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(HERE/"inflate_fast.cpp"), "-o", str(target)], check=True)
        lib = ct.CDLL(str(target))
        point = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
        dest = np.ctypeslib.ndpointer(dtype=np.uint64, flags=("C_CONTIGUOUS", "ALIGNED"))
        lib.dissect.argtypes = [ct.c_int, point, ct.c_int, point, ct.c_int, dest]
        lib.dissect.restype = ct.c_int
        return lib


@cache
def inputs(n):
    if not 2 <= n <= 8:
        raise ValueError(n)
    rows = []
    for i, shape in enumerate(t.species(n)):
        for v in t.forms(shape):
            u, w = v[0]
            rows.append([i, *(a for x, y in v for a in (x-u, y-w))])
    return np.array(rows, np.int32)


def enumerate_sets(n, j):
    forms = inputs(n)
    board = np.array(t.scale(t.species(n)[j]), np.int32)
    space = 1024
    while True:
        out = np.empty((space, 5), dtype=np.uint64)
        count = native().dissect(n, board, len(forms), forms, space, out)
        if count <= space:
            return out[:count][out[:count, 0].argsort()]
        space = count


def read(key):
    mask = 0
    while key:
        mask |= 1 << ((key & 65535) - 1)
        key >>= 16
    return mask


def decode(row):
    key, *ops = map(int, row)
    return read(key), tuple((p & 0xffffffff, p >> 32) for p in ops)


@cache
def book(n):
    inputs(n)
    return tuple(dict(decode(row) for row in enumerate_sets(n, j))
                 for j in range(len(t.species(n))))
