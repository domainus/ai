"""Compile once per board. Reuse the same backward tests for all restarts."""
import ctypes as ct
from operator import index
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import shuttle_proof as proof
from .domain import HERE


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder) / "shuttle.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC",
                        str(HERE / "shuttle_order.cpp"), "-o", str(lib)], check=True)
        dll = ct.CDLL(str(lib))
    dll.shuttle_filter.argtypes = [ct.c_int]*5 + [ct.c_void_p]*7
    dll.shuttle_filter.restype = ct.c_int
    dll.shuttle_walk.argtypes = [ct.c_int]*8 + [ct.c_void_p]*9
    dll.shuttle_walk.restype = None
    dll.shuttle_guided.argtypes = [ct.c_int]*10 + [ct.c_void_p]*12
    dll.shuttle_guided.restype = None
    dll.shuttle_order.argtypes = [ct.c_int]*6 + [ct.c_void_p]*7
    dll.shuttle_order.restype = ct.c_int
    dll.shuttle_pack.argtypes = [ct.c_int]*3 + [ct.c_void_p]*4
    dll.shuttle_pack.restype = None
    dll.shuttle_ordered.argtypes = [ct.c_int]*9 + [ct.c_void_p]*11
    dll.shuttle_ordered.restype = None
    return dll


def pointers(*arrays):
    return [None if a is None else a.ctypes.data for a in arrays]


@dataclass
class Task:
    cells: int
    steps: int
    facts: np.ndarray
    first: np.ndarray
    last: np.ndarray
    events: np.ndarray


def compile_task(grid, s):
    if len(s) > 400:
        raise ValueError("board size")
    steps = grid.budget(s)
    facts, first, last, events = proof.events(grid, s)
    if not 0 < len(facts) <= 8192 or len(events) > 1_000_000:
        raise ValueError("nonterminal task within table capacity required")
    return Task(len(s), steps, np.array(facts, np.int32), np.array(first, np.int32),
                np.array(last, np.int32), np.array(events, np.int32).reshape(-1, 4))


@dataclass
class Table:
    task: Task
    ops: np.ndarray
    rows: np.ndarray | None
    work: np.ndarray
    rejected: bool

    def solve(self, keys, cap, clauses=()):
        keys = np.ascontiguousarray(keys, dtype=np.uint64)
        if self.rejected or keys.ndim != 1 or not 1 <= len(keys) <= 256 or not 1 <= cap <= 2**24:
            raise ValueError("bad walk request")
        t = self.task
        paths = np.full((len(keys), t.steps, 2), -1, np.int32)
        stats = np.zeros((len(keys), 6), np.int64)
        packed = pack(len(self.ops), clauses)
        native().shuttle_walk(len(t.facts), t.cells, len(t.first), len(self.ops), t.steps,
                              cap, len(keys), len(packed),
                              *pointers(t.facts, t.first, t.last, self.ops, self.rows,
                                        keys, paths, stats, packed))
        return stats, paths


def pack(count, clauses):
    if not len(clauses):
        return np.empty((0, 64), np.int32)
    # Inputs are clauses over indices of the current table's surviving events.
    pad = np.iinfo(np.int32).min
    packed = []
    for group in clauses:
        if not 1 <= len(group) <= 64:
            raise ValueError("clause length")
        if len(packed) % 64 + len(group) > 64:
            packed.extend([pad] * (-len(packed) % 64))
        for i in group:
            j = index(i)
            if not 0 <= j < count:
                raise ValueError("event index")
            packed.append(j)
        packed[-1] = ~packed[-1]
    packed.extend([pad] * (-len(packed) % 64))
    if len(packed) > 64 * 8192:
        raise ValueError("pack too large")
    return np.array(packed, np.int32).reshape(-1, 64)


def prepare(t, width=2):
    work = np.zeros(3, np.int64)
    if width == 0:
        return Table(t, t.events, None, work, False)
    if width not in (1, 2, 3, 4, 5, 6):
        raise ValueError("unknown width")
    n = len(t.facts)
    if width >= 5 and len(t.events) * ((n+63)//64) > 32_000_000:
        raise ValueError("frame capacity")
    rows = np.empty((n, (n+63)//64), np.uint64) if width >= 2 else None
    ids = np.empty(len(t.events), np.int32)
    count = native().shuttle_filter(n, len(t.first), len(t.events), width, t.cells,
                                    *pointers(t.facts, t.first, t.last, t.events, ids, rows, work))
    return Table(t, t.events[ids[:max(0, count)]], rows if count >= 0 else None, work, count < 0)
