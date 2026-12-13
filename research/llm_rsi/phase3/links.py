"""Check conditional evidence by exhaustive enumeration of all probe outcomes."""
from collections import defaultdict
import ctypes as ct
from functools import lru_cache

from . import cases as c, implication as d, shortlist as h

MODE = {"survivor": 4, "joint": 5}
ALL = (1 << (1 << c.WIDTH))-1
# Even literals are edge hypotheses. Odd literals are equality hypotheses.
WORLDS = tuple(sum(1 << j for j in range(1 << c.WIDTH) if (j >> (i//2)) & 1 == i % 2)
               for i in range(2*c.WIDTH))


@lru_cache(1)
def kernel():
    lib = h.compile_kernel("links", "linked")
    i, p = ct.c_int, ct.POINTER(ct.c_int)
    lib.certain.argtypes = [i, p, i, i, p]
    lib.certain.restype = i
    return lib


def solve(problem, menu, table, cap, key, mode="joint"):
    if mode == "agree":
        return h.solve(problem, menu, table, cap, key)
    return h.invoke(problem, menu, table, cap, key, kernel().linked, MODE[mode])


def infer(g, moves, code):
    if code <= 9:
        return d.consequences(g, moves, code == 9)
    if code not in (10, 11) or len(moves) != c.WIDTH:
        raise ValueError("probe combination")
    maps = defaultdict(int), defaultdict(int)
    allowed = ALL
    for i, (a, b) in enumerate(moves):
        for same in (False, True):
            worlds = WORLDS[2*i+same]
            outcome = d.facts(g, a, b, same)
            if outcome is None:
                allowed &= ~worlds
                continue
            maps[int(not same)][a, b] |= worlds
            for labels, facts in zip(maps, outcome, strict=True):
                for pair in facts:
                    labels[pair] |= worlds
    if code == 11:
        for pair in maps[0].keys() & maps[1].keys():
            allowed &= ~(maps[0][pair] & maps[1][pair])
    if not allowed:
        return None
    return tuple({p for p, mask in labels.items() if not (allowed & ~mask)} for labels in maps)


def verify(graph, proof, cap, mode="joint"):
    if mode == "agree":
        return d.verify(graph, proof, cap, mode)
    return d.replay(graph, proof, cap, 6+MODE[mode], False, infer)
