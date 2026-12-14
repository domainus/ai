"""Public construction of tile libraries that work at multiple workshops."""

from dataclasses import dataclass
from functools import cache
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import weakref

import numpy as np

from . import inflate as t, inflate_fast as fast

HERE = Path(__file__).parent


@cache
def rules(n):
    book = fast.book(n)
    rows = [[i+1, *(k+1 for k in t.indices(q)), *([0]*(4-q.bit_count()))]
            for i, row in enumerate(book) for q in row]
    return np.array(rows, np.int32).T.copy()


def kernel(n, sites):
    # Bit j in reach[i] marks a workshop with tool i. Each workshop needs
    # its own dissection for every authorized type in the shared library.
    x = len(t.species(n))
    reach = np.zeros(x+1, np.uint64)
    for j, mask in enumerate(sites):
        if not 0 < mask < 1 << x:
            raise ValueError("bad inventory")
        reach[[i+1 for i in t.indices(mask)]] |= np.uint64(1 << j)
    reach[0] = (1 << len(sites))-1
    table = rules(n)
    while True:
        i, a, b, c, d = table
        possible = reach[i] & reach[a] & reach[b] & reach[c] & reach[d]
        yes = np.zeros_like(reach)
        np.bitwise_or.at(yes, i, possible)
        drop = (reach != yes)
        drop[0] = False
        if not drop.any():
            return reach[1:], table[:, possible != 0]
        reach[drop] = 0
        table = table[:, possible != 0]


def bits(row):
    return int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")


@dataclass
class Factory:
    n: int
    sites: tuple
    reach: np.ndarray
    stock: int
    ptr: int

    @property
    def count(self):
        return len(t.species(self.n))

    def requests(self, rng, batch, width):
        if not 0 < width <= self.stock.bit_count() or batch <= 0:
            raise ValueError("bad order size")
        live = list(t.indices(self.stock))
        jobs = np.zeros((batch, self.count), np.uint8)
        for row in jobs:
            row[rng.choice(live, width, replace=False)] = 1
        return jobs


def plant(n, sites):
    if not 2 <= n <= 8 or not 1 <= len(sites) <= 64:
        raise ValueError("bad workshop sizes")
    reach, table = kernel(n, sites)
    ids, a, b, c, d = table.astype(np.uint64)
    calls = a | b << 16 | c << 32 | d << 48
    lib = native()
    ptr = lib.inventory(len(reach), reach, len(ids), ids.astype(np.int32), calls)
    factory = Factory(n, tuple(sites), reach, bits(reach > 0), ptr)
    weakref.finalize(factory, lib.release, ptr)
    return factory


@cache
def native():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"factory.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(HERE/"factory.cpp"), "-o", str(target)], check=True)
        lib = ct.CDLL(str(target))

        def arr(dtype):
            return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))

        i = ct.c_int
        a, b, c = arr(np.uint64), arr(np.uint8), arr(np.float64)
        ptr = ct.c_void_p
        lib.inventory.argtypes = [i, a, i, arr(np.int32), a]
        lib.inventory.restype = ptr
        lib.release.argtypes = [ptr]
        lib.release.restype = None
        lib.assemble.argtypes = [ptr, i, i, b, b, a, c, b, arr(np.int64)]
        lib.assemble.restype = None
        return lib


def build(factory, requests, keys, price, basis=None):
    n = factory.count
    jobs = len(requests)
    keys = np.ascontiguousarray(keys, dtype=np.uint64)
    cost = np.ascontiguousarray(np.broadcast_to(price, (jobs, n)), dtype=np.float64)
    basis = requests if basis is None else np.ascontiguousarray(basis)
    if (requests.shape != (jobs, n) or requests.dtype != np.uint8 or not 0 < jobs < 100000
            or keys.shape != (jobs,) or not np.all((cost >= 0) & (cost <= 100))
            or basis.shape != (jobs, n) or basis.dtype != np.uint8
            or (basis > 1).any() or (requests > basis).any() or bits(basis.max(0)) & ~factory.stock):
        raise ValueError("invalid jobs")
    output = np.empty((jobs, n), np.uint8)
    stats = np.empty((jobs, 5), np.int64)
    native().assemble(factory.ptr, n, jobs, np.ascontiguousarray(requests),
                      np.ascontiguousarray(basis), keys, cost, output, stats)
    return output, stats


def replay(factory, requests, out):
    if (requests.shape != out.shape or out.dtype != np.uint8 or requests.dtype != np.uint8
            or (out > 1).any() or (out < requests).any()):
        raise ValueError("missing request")
    book = fast.book(factory.n)
    for row in out:
        m = bits(row)
        if m & ~factory.stock:
            raise ValueError("unauthorized tool")
        for i in t.indices(m):
            if not supports(book[i], m, factory.sites, i):
                raise ValueError("missing recipe")


def supports(row, m, sites, i):
    # Verify independently from the original sites, including deactivated tools.
    for site in sites:
        if (site >> i) & 1:
            available = site & m
            for q in row:
                if q & available == q:
                    break
            else:
                return False
    return True
