"""Acyclic exact cover. Proof levels index assignments, not route time."""
import ctypes as ct
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE
from .shuttle_table import pointers
from .shuttle_jump import Walk
from .shuttle_message import Factor


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder) / "cover.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC",
                        str(HERE / "shuttle_cover.cpp"), "-o", str(lib)], check=True)
        dll = ct.CDLL(str(lib))
    dll.shuttle_cover.argtypes = [ct.c_int]*5 + [ct.c_double] + [ct.c_void_p]*8
    dll.shuttle_cover.restype = None
    return dll


def axes(t, f, w):
    token, site = t.facts.T
    x, y = np.divmod(site, w)
    step = np.where(x[f.a] != x[f.c], np.minimum(x[f.a], x[f.c]),
                    t.cells + np.minimum(y[f.a], y[f.c]))
    _, axis = np.unique(token[f.a]*(2*t.cells)+step, return_inverse=True)
    if axis.max()+1 != 2*t.steps:
        raise ValueError("missing boundary")
    return (axis+2*t.steps).astype(np.int32)


class Cover:
    def __init__(self, order):
        self.table = tab = order.table
        t, m = tab.task, len(tab.ops)
        if tab.rejected or not 1 <= t.steps <= 512 or not 1 <= m <= 4096:
            raise ValueError("expected an open proof within capacity")
        self.factor = f = Factor.build(tab, order.width)
        self.moves = t.facts[tab.ops[:, :2], 1]
        self.rank = f.rank.astype(np.int32)
        self.axis = axes(t, f, order.width)
        token = np.zeros(2*t.steps, np.int32)
        token[self.rank] = t.facts[f.a, 0]
        self.next = np.full(len(token), -1, np.int32)
        same = np.flatnonzero(token[:-1] == token[1:])
        self.next[same] = same+1

        keep = order.keep
        relation = order.unpack()[np.ix_(keep, keep)]
        both = relation | relation.T
        self.rows = np.zeros((m, (m+63)//64), np.uint64)
        data = np.packbits(both, axis=1, bitorder="little")
        self.rows.view(np.uint8)[:, :data.shape[1]] = data

    def run(self, keys, cap, score=0., *, mode="jump", gain=0., axis=False):
        """Stats: status, assignments, forks, empty, skipped siblings, sorts, cycles."""
        keys = np.ascontiguousarray(keys, dtype=np.uint64)
        if keys.ndim != 1 or not 1 <= len(keys) <= 256 or not 1 <= cap <= 2**24:
            raise ValueError("bad cover budget")
        score = np.ascontiguousarray(np.broadcast_to(score, len(self.moves)), dtype=np.float64)
        kind = ("leaf", "cycle", "jump").index(mode)
        if not np.all(np.isfinite(score)) or not np.isfinite(gain):
            raise ValueError("bad score")
        h = self.table.task.steps
        stats = np.zeros((len(keys), 7), np.int64)
        events = np.zeros((len(keys), h), np.int32)
        native().shuttle_cover(h, len(score), len(keys), cap, kind, gain,
                               *pointers(self.rank, self.axis if axis else None, self.next,
                                         self.rows, keys, score, stats, events))
        if (stats[:, 0] == -2).any():
            raise ArithmeticError("duplicate obligation in supplied relation")
        paths = self.moves[events]
        paths[stats[:, 0] != 1] = -1
        return Walk(stats, paths, None, None)
