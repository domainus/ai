"""Check proofs using deductions common to two hypothetical color relations."""

import ctypes as ct
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import subprocess
import tempfile

from . import cases as c, obstruction as o, refutation

METHODS = ("branch", "force", "agree")
OPTIONS = METHODS+("winner",)


@lru_cache(1)
def kernel():
    with tempfile.TemporaryDirectory() as folder:
        so = Path(folder)/"implication.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_name("implication.cpp")), "-o", str(so)], check=True)
        lib = ct.CDLL(str(so))
        i = ct.c_int
        p = ct.POINTER(i)
        lib.agree.argtypes = [i, i, p, p, p, i, ct.c_uint64, i, ct.POINTER(i*9), p]
        lib.agree.restype = i
        return lib


def solve(problem, tactics, w, budget, key, mode):
    args = problem.pack(tactics, w, budget, key)
    rows = ((ct.c_int*9)*budget)()
    stats = (ct.c_int*5)()
    cost = kernel().agree(*args, OPTIONS.index(mode), rows, stats)
    used = stats[0]+stats[3]+stats[4]
    # A colorable branch can terminate the search before its cap.
    if not 0 <= used <= budget or cost not in (used, budget+1):
        raise ValueError("bad search count")
    proof = tuple(tuple(r) for r in rows[:cost]) if cost <= budget else None
    return proof, list(stats)


def branch(g, a, b, equal):
    h = {k: v.copy() for k, v in g.items()}
    if equal:
        c.contract(h, a, b)
    else:
        h[a].add(b)
        h[b].add(a)
    return h


def facts(g, a, b, equal, project=True):
    h = branch(g, a, b, equal)
    parent = {b: a} if equal else {}
    if c.normalize(h, parent):
        return None
    if not project:
        return set(), set()
    if not parent:
        return set(), {(a, b)}
    # Expand each surviving class to original names. Deleted vertices give no facts.
    groups = {i: set() for i in h}
    for i in g:
        j = i
        while j in parent:
            j = parent[j]
        if j in h:
            groups[j].add(i)
    same, diff = set(), set()
    for i, vs in groups.items():
        same.update(combinations(sorted(vs), 2))
        for j in h[i]:
            if i < j:
                diff.update((min(u, v), max(u, v)) for u in vs for v in groups[j] if v not in g[u])
    return same, diff


def consequences(g, moves, both):
    """None is a contradiction. Empty sets mean no useful information."""
    same, diff = set(), set()
    for a, b in sorted(set(moves)):
        e = facts(g, a, b, False, both)
        # Without a merge on the added-edge side, only (a,b) is new.
        # The equality side cannot also assert a != b.
        q = facts(g, a, b, True, both and e is not None and e != (set(), {(a, b)}))
        if e is None and q is None:
            return None
        if e is None:
            same.add((a, b))
        elif q is None:
            diff.add((a, b))
        elif both:
            same.update(e[0] & q[0])
            diff.update(e[1] & q[1])
    return same, diff


def apply(g, result):
    if result is None:
        return True
    same, diff = result
    if not same and not diff:
        raise ValueError("no progress")
    for a, b in diff:
        g[a].add(b)
        g[b].add(a)
    names = {v: v for v in g}
    for i, j in sorted(same):
        a, b = sorted((names[i], names[j]))
        if a == b:
            continue
        if a in g[b]:
            return True
        c.contract(g, a, b)
        names = {k: a if v == b else v for k, v in names.items()}
    return False


def verify(graph, proof, cap, mode):
    return replay(graph, proof, cap, 7+min(OPTIONS.index(mode), 2), mode == "winner",
                  lambda g, moves, code: consequences(g, moves, code == 9))


def replay(graph, proof, cap, limit, winner, infer):
    if (not refutation.valid(graph) or o.size(graph) > c.LIMIT or type(proof) is not tuple
            or type(cap) is not int or not 1 <= cap <= 96 or len(proof) > cap):
        raise ValueError("statement or length")
    stack = [{i: set(ns) for i, ns in enumerate(o.neighbors(graph))}]
    j = 0
    while stack:
        g = stack.pop()
        if c.normalize(g):
            continue
        if j == len(proof):
            raise ValueError("open branch")
        row = proof[j]
        j += 1
        if (type(row) is not tuple or len(row) != 9 or any(type(k) is not int for k in row)
                or not 0 <= row[0] <= limit):
            raise ValueError("malformed round")
        moves = [divmod(k, c.LIMIT) for k in row[1:]]
        if any(a not in g or b not in g or a >= b or b in g[a] for a, b in moves):
            raise ValueError("invalid probe")
        if winner and row[0] >= 8 and len(set(moves)) != 1:
            raise ValueError("not a single probe")
        if row[0] < 8:
            u, v = moves[row[0]]
            stack.extend(branch(g, u, v, flag) for flag in (True, False))
        elif not apply(g, infer(g, moves, row[0])):
            stack.append(g)
    if j != len(proof):
        raise ValueError("extra rounds")
    return j
