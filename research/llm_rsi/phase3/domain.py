"""Public planted 3-coloring. The solver receives an edge list and an independent seed."""

import ctypes as ct
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
FEATURES = "OGBFDAVTRWNX"
GATES = "ASPMGHLC"
SLOTS = 6
EMPTY = "+0OA"
INITIAL = (EMPTY,)*SLOTS


def seed(*parts):
    return int.from_bytes(sha256(json.dumps(parts).encode()).digest()[:8], "big")


@dataclass(frozen=True)
class Graph:
    n: int
    edges: tuple
    key: int

    def __post_init__(self):
        if not 9 <= self.n <= 2000 or not self.edges or len(set(self.edges)) != len(self.edges):
            raise ValueError("graph size or duplicated edges")
        if any(not 0 <= i < j < self.n for i, j in self.edges):
            raise ValueError("bad edge")


def public_graph(key, n, shifted=False):
    rng = Random(key)
    part = [i % 3 for i in range(n)]
    rng.shuffle(part)
    # A public transfer split has two communities and a slightly different density.
    allowed = [(i, j) for i in range(n) for j in range(i+1, n) if part[i] != part[j]]
    m = round(n*rng.uniform(2.15, 2.65))
    if shifted:
        rng.shuffle(allowed)
        allowed.sort(key=lambda p: rng.random()*(1 if (p[0] < n//2) == (p[1] < n//2) else 1.8))
        edges = allowed[:m+n//8]
    else:
        edges = rng.sample(allowed, m)
    # Drop the planting. Randomize vertex labels in both populations.
    perm = list(range(n))
    rng.shuffle(perm)
    return Graph(n, tuple(sorted(tuple(sorted((perm[i], perm[j]))) for i, j in edges)), key)


def compile_rule(rule):
    if len(rule) != SLOTS:
        raise ValueError("six fixed instructions")
    code = []
    for word in rule:
        if (len(word) != 4 or word[0] not in "+-" or word[1] not in "0123456789"
                or word[2] not in FEATURES or word[3] not in GATES):
            raise ValueError("illegal instruction")
        code.extend((int(word[:2]), FEATURES.index(word[2]), GATES.index(word[3])))
    return (ct.c_int*len(code))(*code)


def oracle(graph, colors):
    return (len(colors) == graph.n and all(c in (0, 1, 2) for c in colors)
            and all(colors[u] != colors[v] for u, v in graph.edges))


class Engine:
    source = "repair.cpp"
    words = 3*SLOTS

    def __init__(self):
        with tempfile.TemporaryDirectory() as work:
            so = Path(work)/"repair.so"
            subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", str(HERE/self.source),
                            "-o", str(so)], check=True)
            self.run = getattr(ct.CDLL(str(so)), Path(self.source).stem)
        ptr = ct.POINTER(ct.c_int)
        self.run.argtypes = [ct.c_int, ct.c_int, ptr, ct.c_int, ct.c_uint64, ptr, ptr]
        self.run.restype = ct.c_int
        self.arrays = {}

    def solve(self, graph, code, key, sweeps):
        if not 1 <= sweeps <= 512 or not isinstance(code, ct.c_int*self.words):
            raise ValueError("repair budget or code")
        if graph not in self.arrays:
            raw = [v for pair in graph.edges for v in pair]
            self.arrays[graph] = (ct.c_int*len(raw))(*raw)
        out = (ct.c_int*graph.n)()
        bad = self.run(graph.n, len(graph.edges), self.arrays[graph], graph.n*sweeps, key, code, out)
        if bad < 0:
            raise ValueError("bad instruction")
        return bad, tuple(out)
