"""Scores for scheduler moves. Teacher weights only enter after an attempt ends."""

import ctypes as ct
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import pallet as p
from .domain import HERE, seed
from .dock_model import CONTEXT

D = 16
C = len(CONTEXT)
START = np.array([0.6, 0., -1.]+[0.]*(D-3))


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"dock.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC", str(HERE/"dock.cpp"),
                        "-o", str(lib)], check=True)
        ops = ct.CDLL(str(lib))
    ptr, i = ct.c_void_p, ct.c_int
    ops.courses.argtypes = [i, i]+[ptr]*3+[i, i]+[ptr]*5
    ops.courses.restype = i
    return ops


@dataclass
class Run:
    words: np.ndarray
    stats: np.ndarray
    lengths: np.ndarray
    types: np.ndarray | None
    grad: np.ndarray | None
    ll: np.ndarray | None

    @property
    def win(self):
        return self.stats[..., 0] == self.lengths[:, None]

    def design(self, batches, base=0.):
        """Exact linear map from a penalty change to each batch's solver step."""
        if batches <= 0 or len(self.words) % batches or self.grad is None:
            raise ValueError("missing trajectories")
        rows = len(self.words)//batches
        g = self.grad.reshape(batches, rows, -1, 64, D)
        reward = self.win.reshape(batches, rows, -1).astype(float)
        start = np.einsum("bjt,bjtd->bd", reward-base, g.sum(-2))
        matrix = np.zeros((batches, C, D))
        valid = self.types >= 0
        i, j, k = valid.nonzero()
        np.add.at(matrix, (i//rows, self.types[i,j,k]), -self.grad[i,j,k])
        return start, matrix


def check_raw(raw):
    """The numeric interface accepts only generated, validated panels."""
    if (raw.dtype != np.uint64 or not raw.flags.c_contiguous or raw.ndim != 2
            or raw.shape[1] != p.ROW or not 0 < len(raw) < 2**19):
        raise ValueError("bad panel")
    paths = raw[:, 2:].reshape(len(raw), p.BOXES, p.LENGTH+1)
    size = paths[..., 0]
    if raw[:, 1].max() >= 64 or paths.max() >= 64 or np.any((size[:, 1:] > 0) & (size[:, :-1] == 0)):
        raise ValueError("bad track")
    h = (size.sum(-1)-np.count_nonzero(size, axis=-1)).astype(int)
    if size.max() > p.LENGTH or not np.all((h > 0) & (h <= 64)):
        raise ValueError("bad length")
    return h


def run(raw, key, w=START, *, tries=1, strong=False, dynamic=False, trace=True):
    length = check_raw(raw)
    b = len(raw)
    if not (1 <= tries <= 64 and b*tries < 2**20):
        raise ValueError("bad batch")
    weights = np.ascontiguousarray(np.broadcast_to(w, (b, D)), dtype=np.float64)
    if not np.isfinite(weights).all() or abs(weights).max() > 10000:
        raise ValueError("bad weights")
    keys = np.random.default_rng(seed("course", key)).bit_generator.random_raw((b,tries))
    shape = b, tries, 64
    words = np.zeros(shape, np.uint8)
    stats = np.zeros((b,tries,3), np.int32)
    types = np.full(shape, -1, np.int16) if trace else None
    grad = np.zeros((*shape,D)) if trace else None
    ll = np.zeros(shape) if trace else None
    status = native().courses(b, tries, raw.ctypes.data, keys.ctypes.data, weights.ctypes.data,
                              strong, dynamic, words.ctypes.data, stats.ctypes.data,
                              *(x.ctypes.data if trace else None for x in (types,grad,ll)))
    if status != -1 or np.any((stats[...,2]>=0) & (length[:,None]==stats[...,0])):
        raise ArithmeticError("generator or proof disagrees with witness")
    return Run(words, stats, length, types, grad, ll)
