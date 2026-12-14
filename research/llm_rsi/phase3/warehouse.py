"""Public warehouse panels. Keep the generator schedule out of solver inputs."""

import ctypes as ct
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import pallet as p
from .domain import HERE, seed


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"warehouse.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC", str(HERE/"warehouse.cpp"),
                        "-o", str(lib)], check=True)
        ops = ct.CDLL(str(lib))
    ptr, i = ct.c_void_p, ct.c_int
    ops.layouts.argtypes = [i]*5+[ptr]*4
    ops.layouts.restype = i
    return ops


def generate(key, b, n, h, walls, split=None):
    if split is None:
        split = h//2
    if not (1 <= n <= p.BOXES and 0 <= walls <= 24 and 1 <= h <= min(64, n*(p.LENGTH-1))
            and 0 <= split <= h and 1 <= b <= 2**19):
        raise ValueError("bad job layout")
    rng = np.random.default_rng(seed("loads", key, n, h, walls, split))
    keys = rng.bit_generator.random_raw(b)
    raw = np.zeros((b, p.ROW), np.uint64)
    sol = np.zeros((b, 64), np.uint8)
    tries = np.empty(b, np.int32)
    fail = native().layouts(b, n, h, split, walls, keys.ctypes.data, raw.ctypes.data,
                            sol.ctypes.data, tries.ctypes.data)
    if fail >= 0:
        raise RuntimeError(f"failed at {fail} of {b}")
    return raw, sol[:, :h].copy(), tries


def unpack(raw):
    plan = []
    for row in raw:
        floor, robot, *code = map(int, row)
        tracks = []
        for i in range(0, len(code), p.LENGTH+1):
            if code[i]:
                tracks.append(tuple(code[i+1:i+1+code[i]]))
        plan.append(p.Plan(floor, robot, tuple(tracks)))
    return plan
