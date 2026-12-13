"""Frozen rules for translating outcomes into later probe priorities."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

from . import cases as c, teaching as t

EVENT = "AFPCSNB"
WHERE = "XVKTH"
CONTROL = ("true", "blind", "rotated", "mute", "frozen")


@lru_cache(1)
def kernel():
    with tempfile.TemporaryDirectory() as folder:
        so = Path(folder)/"responses.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_name("responses.cpp")), "-o", str(so)], check=True)
        lib = ct.CDLL(str(so))
        i = ct.c_int
        p = ct.POINTER(i)
        lib.respond.argtypes = [i, i, p, p, p, i, ct.c_uint64, p, i, ct.POINTER(i*9), p, p]
        lib.respond.restype = i
        return lib


@lru_cache(512)
def compile_program(recipe):
    if len(recipe) > 7:
        raise ValueError("program length")
    terms = []
    for word in recipe:
        if len(word) != 4 or word[0] not in "+-" or word[1] not in "123456789":
            raise ValueError("update strength")
        power = (1 << (int(word[1])-1)) * (1 if word[0] == "+" else -1)
        terms.extend([EVENT.index(word[2]), WHERE.index(word[3]), power])
    return c.vector(terms+[0]*(21-len(terms)))


def run(problem, tactics, recipe, cap, key, control="true"):
    args = problem.pack(tactics, t.EXPERT, cap, key)
    rows = ((ct.c_int*9)*cap)()
    stats = (ct.c_int*5)()
    tape = (ct.c_int*(cap*16))()
    cost = kernel().respond(*args, compile_program(recipe), CONTROL.index(control), rows, stats, tape)
    used = stats[0]+stats[3]+stats[4]
    if not 0 <= used <= cap or cost not in (used, cap+1):
        raise ValueError("invalid response")
    proof = tuple(tuple(r) for r in rows[:cost]) if cost <= cap else None
    return proof, list(stats), bytes(tape)[:used*16*ct.sizeof(ct.c_int)]
