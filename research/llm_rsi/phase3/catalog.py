"""Translate a graph to admissible binary calls. Retain witnesses, not its creation history."""
from collections import defaultdict
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

from . import obstruction as o, refutation as check


@lru_cache(1)
def kernel():
    with tempfile.TemporaryDirectory() as folder:
        so = Path(folder)/"cuts.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_name("partitions.cpp")), "-o", str(so)], check=True)
        f = ct.CDLL(str(so)).partitions
        ptr = ct.POINTER(ct.c_int)
        f.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ct.c_int]
        f.restype = ct.c_int
        return f


def equal(g):
    """Candidate generators only. The final mass and adjacency checks are exact."""
    n = o.size(g)
    edges = (ct.c_int*(2*len(g)))(*(x for ij in g for x in ij))
    cap = 16
    buffer = (ct.c_int*(cap*(n+2)))()
    k = kernel()(n, len(g), edges, buffer, cap)
    if k < 0:
        return [cut for cut in o.cuts(g) if 2*check.mass(o.halves(g, cut)[0]) == check.mass(g)]
    adj = list(map(set, o.neighbors(g)))
    allowed = []
    for i in range(k):
        a, b, *side = buffer[i*(n+2):(i+1)*(n+2)]
        x = {j for j, val in enumerate(side) if val}
        y = set(range(n))-{a, b}-x
        if ((adj[a] & adj[b] & y) or min(len(adj[a] & x), len(adj[b] & x)) < 2
                or not adj[a] & y or not adj[b] & y or len((adj[a] | adj[b]) & y) < 3):
            continue
        allowed.append((a, b, sum(1 << j for j in x)))
    return sorted(allowed)


def refine(pair):
    """Simultaneous refinement. A surviving class is only a hint for exact matching."""
    left, right = pair
    colors = [list(map(len, adj)) for adj in pair]
    while True:
        codes = {}
        new = [[codes.setdefault((c[i], tuple(sorted(c[v] for v in neighbors))), len(codes))
                for i, neighbors in enumerate(adj)] for c, adj in zip(colors, pair)]
        if sorted(new[0]) != sorted(new[1]):
            return None
        if len(codes) == len(set(colors[0])):
            return new
        colors = new


def align(g, h):
    if g == h:
        return tuple(range(o.size(g)))
    if len(g) != len(h) or o.size(g) != o.size(h):
        return None
    a, b = o.neighbors(g), o.neighbors(h)
    colors = refine((a, b))
    if not colors:
        return None
    x, y = colors
    group = defaultdict(list)
    for k, val in enumerate(y):
        group[val].append(k)
    order = [-1]*len(a)
    for i in range(len(a)):
        if len(group[x[i]]) == 1:
            order[i] = group[x[i]][0]
    todo = {i for i, w in enumerate(order) if w < 0}
    route = []
    while todo:
        v = min(todo, key=lambda i: (sum(w in todo for w in a[i]), len(group[x[i]]), i))
        route.append(v)
        todo.remove(v)
    used = set(order)

    def fill(j):
        if j == len(route):
            return o.relabel(g, order) == h
        v = route[j]
        for t in group[x[v]]:
            if t in used or any(order[i] != -1 and order[i] not in b[t] for i in a[v]):
                continue
            order[v] = t
            used.add(t)
            if fill(j+1):
                return True
            order[v] = -1
            used.remove(t)
        return False
    return tuple(order) if fill(0) else None


class Index:
    def __init__(self, graphs):
        self.graphs = graphs
        self.slots = defaultdict(list)
        for i, g in enumerate(graphs):
            self.slots[o.signature(g)].append(i)

    def matches(self, g):
        for i in self.slots[o.signature(g)]:
            image = align(g, self.graphs[i])
            if image is not None:
                yield i, image

    def plans(self, g):
        """One proof proposal for each compatible unordered pair of names."""
        found = {}
        for cut in equal(g):
            a, b = o.halves(g, cut)
            for i, m in self.matches(a):
                for j, n in self.matches(b):
                    proof = ("split", cut, ("call", i, m), ("call", j, n))
                    found.setdefault((min(i, j), max(i, j)), proof)
        return found
