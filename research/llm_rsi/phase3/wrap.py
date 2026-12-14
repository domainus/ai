"""Sequential extension of a verifiable conditional register operation."""

import ctypes as ct
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import and_word as w
from .domain import HERE, seed

D = 24
CUES = "ABCDEFGHIJKLMNOPQRSTUVWX"
MAX = 12


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"wrap.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC", str(HERE/"wrap.cpp"),
                        "-o", str(lib)], check=True)
        ops = ct.CDLL(str(lib))
    ptr, integer = ct.c_void_p, ct.c_int
    ops.routes.argtypes = [integer, integer, ct.c_uint64, ptr]
    ops.routes.restype = None
    ops.run.argtypes = [integer]*4+[ptr, ptr, integer]+[ptr]*5
    ops.run.restype = integer
    return ops


def series(n, key, size, h, m):
    if not (6 <= n <= 31 and 1 <= h <= MAX and 1 <= m <= 128 and size > 0 and size*h*m < 2**28):
        raise ValueError("bad route pool")
    out = np.empty((size, h, m, 8), np.uint8)
    native().routes(n, size*h*m, seed("pulses", n, key), out.ctypes.data)
    return out


@dataclass(frozen=True)
class Play:
    pick: np.ndarray
    info: np.ndarray
    x: np.ndarray
    work: np.ndarray

    @property
    def length(self):
        return (self.pick >= 0).sum(1)


def linear(**kw):
    rule = np.zeros((D+1, D))
    for k, v in kw.items():
        rule[0, CUES.index(k)] = v
    return rule


def play(n, deck, rule, forced=None, *, sample=0, key=None):
    b, h, m, width = deck.shape
    if not (6 <= n <= 31 and 1 <= h <= MAX and 1 <= m <= 128 and b > 0 and b*h*m < 2**28):
        raise ValueError("bad deck dimensions")
    if width != 8 or deck.dtype != np.uint8 or not deck.flags.c_contiguous:
        raise ValueError("bad routes")
    if rule.shape != (D+1, D) or not np.isfinite(rule).all():
        raise ValueError("bad price")
    price = np.ascontiguousarray(rule, dtype=float)
    if forced is None:
        forced = np.full((b, h), -1, np.int32)
    if forced.shape != (b, h) or forced.dtype != np.int32 or not forced.flags.c_contiguous:
        raise ValueError("bad prefix")
    if np.any((forced < -1) | (forced >= m)):
        raise ValueError("bad position")
    stat = np.full((b, h, 4), -1, np.int32)
    x = np.zeros((b, h, D))
    work = np.zeros((b, 4), np.uint64)
    keys = np.random.default_rng(seed("pulse-shadow", key)).bit_generator.random_raw((b, h))
    status = native().run(n, b, h, m, deck.ctypes.data, price.ctypes.data, sample, keys.ctypes.data,
                          forced.ctypes.data, stat.ctypes.data, x.ctypes.data, work.ctypes.data)
    if status or np.any((forced >= 0) & (stat[:, :, 0] != forced)):
        raise ValueError("invalid hardware or forced choice")
    return Play(stat[:, :, 0], stat[:, :, 1:], x, work)


def decode(n, choices):
    """Inline the selected routing record into ordinary positive controls."""
    pulses = [(t, w.swap(n, *map(int, row[:4]))) for t, row in enumerate(choices)]
    echoes = [(t, w.swap(n, *map(int, row[4:]))) for t, row in enumerate(choices)]
    return w.word(n, pulses+list(reversed(echoes)))


def replay(n, choices):
    """Independent check via the accumulated permutation P for every missing set."""
    a, b = w.sockets(n)
    left = np.arange(n, dtype=np.uint8)[None, :]
    right = left
    # Append a possible left gate and prepend a possible right gate.
    for row in choices:
        g, h = [np.array(w.swap(n, *map(int, half)), dtype=np.uint8)
                for half in (row[:4], row[4:])]
        left = np.concatenate((left, left[:, g]))
        right = np.concatenate((right, h[right]))
    p = np.take_along_axis(left, right, axis=1)
    y = np.take_along_axis(p[:, b], np.argsort(p, axis=1), axis=1)
    return bool(np.all(y[1:, a] == np.array(a)[y[1:]]))
