"""Whole token paths conditioned on two ordered, possibly equal events."""
import ctypes as ct
from dataclasses import replace
from functools import cache
from operator import index
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE
from . import shuttle_clause, shuttle_order, shuttle_table
from .shuttle_table import pointers


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"corridor.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC",
                        str(HERE/"shuttle_corridor.cpp"), "-o", str(lib)], check=True)
        dll = ct.CDLL(str(lib))
    dll.corridor_sweeps.argtypes = [ct.c_int]*5+[ct.c_void_p]*8
    dll.corridor_sweeps.restype = ct.c_int
    return dll


def rank_axis(tab, width, limit=128):
    """54G with both families of required steps in the same closure."""
    t, m = tab.task, len(tab.ops)
    if tab.rejected or not 1 <= m <= 4096 or not 0 <= limit <= 4096:
        raise ValueError("expected open table within capacity")
    clauses = shuttle_clause.clauses(tab, width, "both")
    ids = np.array([i for q in clauses for i in q], np.int32)
    bounds = np.cumsum([0, *map(len, clauses)], dtype=np.int32)
    hist = np.zeros((limit+1, 4), np.int64)
    rel = np.empty((m, (m+63)//64), np.uint64)
    count = shuttle_table.native().shuttle_order(
        len(t.facts), len(t.first), m, 1, limit, len(clauses),
        *pointers(t.first, t.last, tab.ops, ids, bounds, hist, rel))
    return shuttle_order.Order(tab, rel, hist[:count+1].copy(), width)


def refine(order, tokens=None, limit=128):
    """Keep the initial order's history. Return new sweep costs and losses separately."""
    tab, w = order.source, index(order.width)
    t, m = tab.task, len(tab.ops)
    k, n = len(t.first), len(t.facts)
    if not 1 <= m <= 4096 or not 0 <= limit <= 4096 or w < 1 or t.cells % w:
        raise ValueError("corridor capacity")
    token, place = t.facts.T
    _, owner = np.unique(token, return_inverse=True)
    owner = owner.astype(np.int32)
    # NumPy scalar widths can promote these distances to int64.
    layer = np.ascontiguousarray(abs(token//w-place//w)+abs(token%w-place%w), np.int32)
    if any(a.dtype != np.int32 or not a.flags.c_contiguous for a in (t.first, t.last, tab.ops)):
        raise ValueError("expected contiguous 32-bit fact indices")
    if not np.all(layer[tab.ops[:, 2:]] == layer[tab.ops[:, :2]]+1):
        raise ValueError("path steps must advance one layer")
    if not np.array_equal(owner[t.first], np.arange(k)) or owner.max() >= k:
        raise ValueError("token indexing")
    ids = np.arange(k, dtype=np.int32) if tokens is None else np.asarray(tokens)
    if ids.ndim != 1 or len(ids) > k or (len(ids) and (
            ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= k)):
        raise ValueError("expected moving token indices")
    ids = np.ascontiguousarray(ids, np.int32)
    r = order.relation.copy(order="C")
    if r.dtype != np.uint64 or r.shape != (m, (m+63)//64) or (
            m % 64 and np.any(r[:, -1] >> (m % 64))):
        raise ValueError("invalid packed order")
    history = np.zeros((limit, 4), np.int64)
    it = native().corridor_sweeps(n, m, k, len(ids), limit, *pointers(
        owner, layer, t.first, t.last, tab.ops, ids, r, history))
    return replace(order, relation=r), history[:it]
