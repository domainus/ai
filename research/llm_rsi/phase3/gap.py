"""Order clauses from failed delivery schedules. Public solver diagnostics."""

import ctypes as ct
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import dock, pallet
from .domain import HERE, seed

EDITS = 2*(pallet.BOXES-1)
AIR = np.array([10., 0., -10.]+[0.]*(dock.D-3))


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"gap.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC", str(HERE/"gap.cpp"),
                        "-o", str(lib)], check=True)
        ops = ct.CDLL(str(lib))
    ops.diagnose.argtypes = [ct.c_int]*3+[ct.c_void_p]*6
    ops.diagnose.restype = ct.c_int
    return ops


def clauses(info):
    """Return the ordered list of (before, after) alternatives."""
    _, _, _, _, e, _, later, earlier = map(int, info)
    return [(e, a) for a in pallet.cells(later)]+[(b, e) for b in pallet.cells(earlier)]


@dataclass
class Cuts:
    h: np.ndarray
    info: np.ndarray
    words: np.ndarray
    scores: np.ndarray | None
    edits: np.ndarray | None

    @property
    def failed(self):
        return self.info[:, 0] < self.h

    @property
    def wins(self):
        return self.scores == self.h[:, None]


def diagnose(raw, key, *, strong=False, probe=True):
    h = dock.check_raw(raw)
    b = len(raw)
    if b*EDITS > 2**24:
        raise ValueError("oversized panel")
    keys = np.random.default_rng(seed("course", key)).bit_generator.random_raw(b)
    info = np.zeros((b, 8), np.uint64)
    words = np.zeros((b, 64), np.uint8)
    scores = np.full((b, EDITS), -1, np.int16) if probe else None
    edits = np.zeros((b, EDITS, 64), np.uint8) if probe else None
    status = native().diagnose(b, strong, probe, raw.ctypes.data, keys.ctypes.data, info.ctypes.data,
                               words.ctypes.data, scores.ctypes.data if probe else None,
                               edits.ctypes.data if probe else None)
    if status != -1:
        raise ArithmeticError(f"invalid input or root refutation at {status}")
    return Cuts(h, info, words, scores, edits)


def times(plan, word):
    start = np.cumsum([0]+[len(p)-1 for p in plan.tracks[:-1]])
    out = np.full(plan.length, 64, np.int16)
    for t, i in enumerate(word):
        out[start[i]] = t
        start[i] += 1
    return out
