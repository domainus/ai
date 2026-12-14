"""Choose an order, restart the scheduler, and keep every installed change."""

import ctypes as ct
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import dock, gap, order_model as om, warehouse
from .domain import HERE, seed

WIDTH = len(om.CONTEXT)
ZERO = np.zeros(WIDTH)


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"order.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC", str(HERE/"order.cpp"),
                        "-o", str(lib)], check=True)
        ops = ct.CDLL(str(lib))
    ops.improve.argtypes = [ct.c_int]*5+[ct.c_void_p]*8
    ops.improve.restype = ct.c_int
    return ops


@dataclass
class Problems:
    raw: np.ndarray
    tapes: np.ndarray
    draws: int
    backtracks: int

    @property
    def size(self):
        return len(self.raw)


def mistakes(key, size, n, h, walls=4, split=None):
    """First size jobs on which the same fixed initial attempt failed."""
    arrays, tapes = [], []
    draws = tries = 0
    left = size
    for i in range(64):
        batch = max(16, 2*left)
        stream = (key, "mistakes", i)
        raw, _, count = warehouse.generate(stream, batch, n, h, walls, split)
        rng = np.random.default_rng(seed("course", stream))
        keys = rng.bit_generator.random_raw(batch)
        failed = gap.diagnose(raw, stream, probe=False).failed
        idx = np.flatnonzero(failed)[:left]
        arrays.append(raw[idx])
        tapes.append(keys[idx])
        draws += batch
        tries += int(count.sum())
        left -= len(idx)
        if not left:
            return Problems(np.concatenate(arrays), np.concatenate(tapes), draws, tries)
    raise ArithmeticError("too few failures")


@dataclass
class Proofs:
    roots: np.ndarray
    stats: np.ndarray
    words: np.ndarray
    log: np.ndarray

    @property
    def hits(self):
        return self.stats[...,0] > 0

    def verify(self, jobs, checked=None):
        """Check all successes against a separate simulator and every installed edge."""
        if len(jobs) != len(self.words):
            raise ValueError("wrong panel")
        if checked is None:
            checked = [set() for _ in jobs]
        for i, b in zip(*np.where(self.hits)):
            job = jobs[i]
            word = self.words[i,b,:job.length].tobytes()
            if word not in checked[i]:
                job.prefix(word)
                checked[i].add(word)
            table = gap.times(job, word)
            a, z, _ = self.log[i,b,:self.stats[i,b,0]].T
            if np.any(table[a] >= table[z]):
                raise ArithmeticError("order violation")
        return int(self.hits.sum())


def run(panel, key, rule=ZERO, *, strong=False, teach=False, tries=1, depth=4):
    b = panel.size
    branches = 2 if teach else tries
    if not (1 <= depth <= 32 and 1 <= branches <= 64 and 0 < b*branches <= 2**20):
        raise ValueError("bad workload")
    dock.check_raw(panel.raw)
    tapes = np.ascontiguousarray(panel.tapes, dtype=np.uint64)
    w = np.ascontiguousarray(rule, dtype=np.float64)
    if tapes.shape != (b,) or w.shape != (WIDTH,) or not np.isfinite(w).all():
        raise ValueError("bad rule or random tape")
    keys = np.random.default_rng(seed("orders", key)).bit_generator.random_raw((b, branches))
    roots = np.full((b, gap.EDITS), -1, np.int16)
    shape = b, branches
    stats = np.zeros((*shape,6), np.int32)
    words = np.zeros((*shape,64), np.uint8)
    log = np.full((*shape,depth,3), -1, np.int16)
    status = native().improve(b, strong, depth, branches, teach, *(v.ctypes.data for v in
                              (panel.raw, tapes, keys, w, roots, stats, words, log)))
    if status != -1:
        raise ValueError(f"requires a feasible job with failed initial attempt at {status}")
    return Proofs(roots,stats,words,log)
