"""Resolve forced swaps and trace which choices matter to a failed proof."""
import ctypes as ct
from dataclasses import dataclass
from functools import cache
from operator import index
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE
from .shuttle_table import pointers

FIELDS = ("forced", "chosen", "exposed", "direct", "one", "every", "last")


@cache
def native():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/"causes.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC",
                        str(HERE/"shuttle_causes.cpp"), "-o", str(lib)], check=True)
        dll = ct.CDLL(str(lib))
    dll.shuttle_causes.argtypes = [ct.c_int]*4+[ct.c_void_p]*10
    dll.shuttle_causes.restype = ct.c_int
    return dll


@dataclass
class Evidence:
    stats: np.ndarray
    paths: np.ndarray
    counts: np.ndarray
    log: np.ndarray | None


def trace(job, keys, cap, score=0., *, record=False, order=None):
    """Order breaks ties between ranks. Scores order swaps within one rank."""
    keys = np.ascontiguousarray(keys, dtype=np.uint64)
    cap = index(cap)
    if keys.ndim != 1 or not 1 <= len(keys) <= 256 or not 1 <= cap <= 2**20:
        raise ValueError("invalid trace size")
    n, h, m = len(keys), job.table.task.steps, len(job.moves)
    if record and n != 1:
        raise ValueError("can record only a single traversal")
    scores = np.ascontiguousarray(np.broadcast_to(score, (n, m)), np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite score")
    if order is not None:
        order = np.ascontiguousarray(np.broadcast_to(order, (n, 2*h)), np.float64)
        if not np.isfinite(order).all():
            raise ValueError("nonfinite priority")
    stats = np.zeros((n, 7), np.int64)
    events = np.empty((n, h), np.int32)
    counts = np.zeros((n, m, len(FIELDS)), np.int32)
    log = np.empty((2*cap+1, 3), np.int32) if record else None
    size = native().shuttle_causes(h, m, n, cap, *pointers(
        job.rank, job.next, job.rows, keys, scores, stats, events, counts, log, order))
    if not 0 <= size <= 2*cap+1 or np.any(stats[:, 0] == -2):
        raise ArithmeticError("invalid assignment history")
    events[stats[:, 0] != 1] = 0
    paths = job.moves[events]
    paths[stats[:, 0] != 1] = -1
    return Evidence(stats, paths, counts, log[:size] if record else None)
