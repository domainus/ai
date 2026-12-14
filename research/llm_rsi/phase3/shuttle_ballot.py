"""Different legal presentations of one verified solution, with identical swap labels."""
import ctypes as ct
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from . import shuttle_table as st
from .domain import HERE


@cache
def library():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"present.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(HERE/"shuttle_ballot.cpp"), "-o", str(path)], check=True)
        dll = ct.CDLL(str(path))
    dll.shuttle_ballots.argtypes = [ct.c_int]*6+[ct.c_uint64]+[ct.c_void_p]*9
    dll.shuttle_ballots.restype = ct.c_int
    return dll


def present(guide, labels, order, key):
    tab = guide.table
    t = tab.task
    size = len(tab.ops)
    y = np.asarray(labels)
    z = np.ascontiguousarray(order, dtype=np.float64)
    if (y.shape != (size,) or not np.isin(y, [0, 1]).all() or y.sum() != t.steps
            or z.shape != (size,) or not np.isfinite(z).all()):
        raise ValueError("invalid certificate or presentation score")
    marked = np.ascontiguousarray(y, dtype=np.int32)
    out = np.full((t.steps, 1+2*t.cells), -1, np.int32)
    fail = library().shuttle_ballots(len(t.facts), t.cells, len(t.first), size, t.steps,
                                     len(guide.book), key, *st.pointers(
                                         t.facts, t.first, t.last, tab.ops, tab.rows,
                                         guide.book, z, marked, out))
    if fail:
        raise ValueError("no complete marked route")
    return out[:, 0], out[:, 1:]


def contests(guide, labels, order, key):
    _, ballots = present(guide, labels, order, key)
    # Omit contests in which every alternative is already marked.
    i, j = np.where(ballots >= 0)
    e = ballots[i, j]
    rows = np.unique(i[~np.asarray(labels, bool)[e]])
    keep = np.isin(i, rows)
    return e[keep], np.searchsorted(rows, i[keep]), len(rows)


def logsum(z, index, count):
    peak = z.new_full((count,), -torch.inf).scatter_reduce_(0, index, z.detach(), "amax")
    return peak+z.new_zeros(count).index_add_(0, index, (z-peak[index]).exp()).log()


def cost(z, marked, event, row, count):
    """Mean negative log probability of continuing within the set."""
    if not count:
        return z.sum()*0.
    x = z[event]
    yes = marked[event]
    return (logsum(x, row, count)-logsum(x[yes], row[yes], count)).mean()
