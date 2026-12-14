"""Native search over a batch of public routing jobs."""

import ctypes as ct
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .domain import HERE, seed

(PARK, CLEAR, ORDER, PEEL, SOLO, LOOK, STRICT, ROOM, REVERSE, PAIRS, FULL) = (1 << i for i in range(11))
BASE = PARK | CLEAR
TEST = BASE | ORDER | PEEL | SOLO
AHEAD = TEST | LOOK
SAFE = AHEAD | STRICT | ROOM
RULES = dict(random=0, park=PARK, clear=BASE, order=BASE | ORDER, peel=TEST ^ SOLO, solo=TEST,
             look=AHEAD, strict=AHEAD | STRICT, room=SAFE, pairs=SAFE | REVERSE | PAIRS,
             full=SAFE | REVERSE | PAIRS | FULL, space=BASE | ROOM, air=BASE | ORDER | ROOM,
             wind=AHEAD | ROOM, back=AHEAD | ROOM | REVERSE)


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"pallet.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC", str(HERE/"pallet.cpp"),
                        "-o", str(lib)], check=True)
        ops = ct.CDLL(str(lib))
    p, i = ct.c_void_p, ct.c_int
    ops.pallet.argtypes = [i, p, i, p, i, i, p, p]
    ops.pallet.restype = None
    ops.inspect_plan.argtypes = [p, p]
    ops.inspect_plan.restype = None
    return ops


def inspect(task):
    if task.length > 64:
        raise ValueError("job too long")
    raw = task.words()
    out = np.zeros(70, np.uint64)
    native().inspect_plan(raw.ctypes.data, out.ctypes.data)
    return tuple(map(int, out[:6+task.length]))


def search(tasks, key, rule, tries=1, cap=64):
    if not (1 <= tries <= 256 and 1 <= cap <= 1 << 24 and 0 < len(tasks)*tries < 1 << 24
            and all(m.length <= 64 for m in tasks)):
        raise ValueError("bad batch")
    size = len(tasks), tries
    raw = np.stack([m.words() for m in tasks])
    keys = np.random.default_rng(seed("pallet-attempt", key)).bit_generator.random_raw(size)
    words = np.zeros((*size, 64), np.uint8)
    stats = np.empty((*size, 3), np.int32)
    native().pallet(len(tasks), raw.ctypes.data, tries, keys.ctypes.data, RULES[rule], cap,
                    words.ctypes.data, stats.ctypes.data)
    return stats, words
