"""Proof search facade and independent replay of case splits."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

from . import obstruction as o, refutation as check

FEATURES = "CDMXPTLHBR"
LIMIT = 128
WIDTH = 8
DIMS = 20


@lru_cache(1)
def kernel():
    with tempfile.TemporaryDirectory() as folder:
        so = Path(folder)/"branch.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_name("branch.cpp")), "-o", str(so)], check=True)
        lib = ct.CDLL(str(so))
        i = ct.c_int
        p = ct.POINTER(i)
        prefix = [i, i, p, p, p, i, ct.c_uint64]
        lib.decide.argtypes = prefix+[p]
        lib.decide.restype = i
        lib.experiment.argtypes = prefix+[p, p, p]
        lib.experiment.restype = i
        return lib


def vector(x):
    return (ct.c_int*len(x))(*x)


class Problem:
    def __init__(self, g):
        if not check.valid(g) or o.size(g) > LIMIT:
            raise ValueError("graph")
        self.graph = g
        self.args = (o.size(g), len(g), vector([i for edge in g for i in edge]))

    def pack(self, tactics, w, budget, key):
        if (len(tactics) != WIDTH or any(len(r) != len(FEATURES) for r in tactics)
                or max(abs(x) for r in tactics for x in r) > 1000
                or len(w) != DIMS or max(map(abs, w)) > 10**8
                or type(budget) is not int or not 1 <= budget <= 96):
            raise ValueError("parameters")
        return (*self.args, vector([x for row in tactics for x in row]), vector(w), budget, key)

    def solve(self, tactics, w, budget, key):
        inputs = self.pack(tactics, w, budget, key)
        actions = (ct.c_int*budget)()
        length = kernel().decide(*inputs, actions)
        if length < 0:
            raise ValueError("invalid instance")
        return None if length > budget else tuple(actions[:length])

    def teach(self, tactics, w, budget, key):
        inputs = self.pack(tactics, w, budget, key)
        feats = (ct.c_int*(WIDTH*DIMS))()
        costs = (ct.c_int*WIDTH)()
        proofs = (ct.c_int*(WIDTH*budget))()
        best = kernel().experiment(*inputs, feats, costs, proofs)
        if best == -2:
            return None
        if best < 0:
            raise ValueError("invalid instance")
        paths = [tuple(proofs[i*budget:i*budget+n]) if n <= budget else None
                 for i, n in enumerate(costs)]
        return dict(best=best, costs=costs[:], cases=paths,
                    x=[feats[i*DIMS:(i+1)*DIMS] for i in range(WIDTH)])


def contract(adj, u, v):
    for w in adj.pop(v):
        adj[w].remove(v)
        adj[w].add(u)
        adj[u].add(w)


def normalize(adj, parent=None):
    """Prune low degree. Adjacent endpoints force all common neighbors to agree."""
    while adj:
        for i in sorted(adj):
            if len(adj[i]) < 3:
                for j in adj.pop(i):
                    adj[j].remove(i)
                break
        else:
            for i in sorted(adj):
                for j in sorted(adj[i]):
                    if j > i and len(adj[i] & adj[j]) >= 2:
                        u, v = sorted(adj[i] & adj[j])[:2]
                        if u in adj[v]:
                            return True
                        if parent is not None:
                            parent[v] = u
                        contract(adj, u, v)
                        break
                else:
                    continue
                break
            else:
                return False
    return False


def verify(g, proof, budget):
    if (not check.valid(g) or o.size(g) > LIMIT or type(proof) is not tuple
            or len(proof) > budget or any(type(x) is not int for x in proof)):
        raise ValueError("statement or proof")
    adj = {i: set() for i in range(o.size(g))}
    for i, j in g:
        adj[i].add(j)
        adj[j].add(i)
    stack = [adj]
    pos = 0
    while stack:
        a = stack.pop()
        if normalize(a):
            continue
        if pos >= len(proof):
            raise ValueError("open case")
        u, v = divmod(proof[pos], LIMIT)
        if not (u in a and v in a and u < v and v not in a[u]):
            raise ValueError("invalid case")
        pos += 1
        b = {i: set(nbrs) for i, nbrs in a.items()}
        contract(b, u, v)
        a[u].add(v)
        a[v].add(u)
        stack.extend((b, a))
    if pos != len(proof):
        raise ValueError("extra instructions")
    return pos
