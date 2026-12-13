"""Extract universally quantified three-color implications from local refutations."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

from . import cases as c, implication, obstruction as o, refutation

ARITY = 63
BOUND = 100_000
STEPS = 48


@dataclass(frozen=True)
class Pattern:
    edges: tuple
    head: tuple  # u, v, equal

    def __post_init__(self):
        u, v, same = self.head
        if (not refutation.valid(self.edges) or o.size(self.edges) > ARITY or
                any(type(x) is not int for x in self.head) or not 0 <= u < v < o.size(self.edges)
                or (u, v) in self.edges or same not in (0, 1)):
            raise ValueError("invalid implication")

    def layout(self):
        rows = o.neighbors(self.edges)
        masks = [sum(1 << v for v in r) for r in rows]
        pairs = tuple(x for m in masks for x in (m & 0xffffffff, m >> 32))
        return (len(rows), *self.head, *pairs, *((0,)*(2*(ARITY-len(rows)))))


@dataclass(frozen=True)
class Search:
    state: int
    steps: tuple
    extensions: int
    remaining: int


@lru_cache(1)
def engine():
    with tempfile.TemporaryDirectory() as folder:
        so = Path(folder)/"horn.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(so)], check=True)
        lib = ct.CDLL(str(so))
        i, p = ct.c_int, ct.POINTER(ct.c_int)
        lib.derive.argtypes = [i, i, p, i, i, i, p, i, i, p, p]
        lib.derive.restype = i
        return lib


@lru_cache(4096)
def program(bank):
    return c.vector([v for pattern in bank for v in pattern.layout()])


def solve(edges, bank=(), head=None, fuel=BOUND, cap=STEPS, *, scan_only=False):
    if (not edges or type(cap) is not int or not 0 <= cap <= 512 or
            type(fuel) is not int or not 0 <= fuel < 2**31):
        raise ValueError("work bounds")
    if any(type(i) is not int or type(j) is not int or not 0 <= i < j < c.LIMIT
           for i, j in edges):
        raise ValueError("edge")
    n = o.size(edges)
    goal, equal = -1, 0
    if scan_only:
        if head is not None or cap != 1:
            raise ValueError("scan the unmodified premise for just one match")
        goal = -2
    if head is not None:
        u, v, equal = head
        if any(type(x) is not int for x in head) or not 0 <= u < v < c.LIMIT or equal not in (0, 1):
            raise ValueError("goal")
        goal = u*c.LIMIT+v
        n = max(n, v+1)
    output = ((ct.c_int*(ARITY+1))*cap)()
    stats = (ct.c_int*3)()
    code = engine().derive(n, len(edges), c.vector([v for p in edges for v in p]), goal, equal,
                           len(bank), program(bank), fuel, cap, ct.cast(output, ct.POINTER(ct.c_int)), stats)
    used, work, size = stats
    if code not in (-1, 0, 1) or not 0 <= used <= cap or not 0 <= work <= fuel:
        raise ValueError("invalid proof search")
    calls = tuple((r[0], tuple(r[1:1+o.size(bank[r[0]].edges)])) for r in output[:used])
    return Search(code, calls, work, size)


def replay(edges, bank, steps, head=None):
    """Check an UNSAT certificate given already checked premises. No search or matching."""
    if not refutation.valid(edges) or type(steps) is not tuple:
        raise ValueError("statement")
    g = {i: set(ns) for i, ns in enumerate(o.neighbors(edges))}
    if head is not None:
        Pattern(edges, head)
        u, v, same = head
        g = implication.branch(g, u, v, not same)
    closed = c.normalize(g)
    for i, image in steps:
        if (closed or type(i) is not int or not 0 <= i < len(bank)
                or type(image) is not tuple or len(image) != o.size(bank[i].edges)
                or any(type(z) is not int or z not in g for z in image)
                or len(set(image)) != len(image)
                or any(image[y] not in g[image[x]] for x, y in bank[i].edges)):
            raise ValueError("bad application")
        u, v, same = bank[i].head
        a, b = sorted((image[u], image[v]))
        if b in g[a]:
            if not same:
                raise ValueError("redundant edge")
            closed = True
        else:
            g = implication.branch(g, a, b, same)
            closed = c.normalize(g)
    if not closed:
        raise ValueError("unresolved")
    return len(steps)


def order(edges, head):
    """Give the matcher connected prefixes, preferring already constrained vertices."""
    ns = {i: set() for edge in edges for i in edge}
    for a, b in edges:
        ns[a].add(b)
        ns[b].add(a)
    u, v, same = head
    if len(ns) > ARITY or u not in ns or v not in ns:
        return None
    index = {}
    while len(index) < len(ns):
        x = max(ns.keys()-index.keys(), key=lambda j: (len(ns[j] & index.keys()), len(ns[j]), -j))
        index[x] = len(index)
    return Pattern(o.relabel(edges, index), (*sorted((index[u], index[v])), same))


def complement(edges, rule, image):
    """Propose the unused edges as a proof of the opposite head. Never trust the guess."""
    used = set(o.relabel(rule.edges, image))
    if not used.issubset(edges):
        raise ValueError("missing occurrence")
    a, b, same = rule.head
    ends = tuple(sorted((image[a], image[b])))
    if ends in edges:
        return None
    other = order(sorted(set(edges)-used), (*ends, 1-same))
    if other is not None and solve(other.edges, (), other.head).state == 1:
        replay(other.edges, (), (), other.head)
        return other
    return None


def mine(edges, head, bank=(), fuel=BOUND):
    """Greedy deletion with a fresh certificate after renaming. Failures still cost work."""
    work = [0, 0]
    def ask(graph, target):
        search = solve(graph, bank, target, fuel)
        work[0] += 1
        work[1] += search.extensions
        return search
    if ask(edges, head).state != 1:
        return None, work
    kept = set(edges)
    for e in edges:
        trial = sorted(kept-{e})
        if trial and ask(trial, head).state == 1:
            kept.remove(e)
    pattern = order(sorted(kept), head)
    if pattern is None:
        return None, work
    proof = ask(pattern.edges, pattern.head)
    if proof.state != 1:
        return None, work
    replay(pattern.edges, bank, proof.steps, pattern.head)
    return (pattern, proof.steps), work
