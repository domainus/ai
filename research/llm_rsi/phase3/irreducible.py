"""Public critical graphs with no immediate common-edge contraction."""
from functools import lru_cache
from itertools import combinations
from random import Random

from . import obstruction as o, wheels
from .domain import seed


def coloring(n, edges):
    adjacent = [0]*n
    for i, j in edges:
        adjacent[i] |= 1 << j
        adjacent[j] |= 1 << i
    used = [0]*3

    def extend(left, k):
        if not left:
            return tuple(next(t for t, z in enumerate(used) if z >> i & 1) for i in range(n))
        best = (-1, -1)
        work = left
        while work:
            bit = work & -work
            work ^= bit
            i = bit.bit_length()-1
            taken = tuple(j for j, mask in enumerate(used) if mask & adjacent[i])
            rank = len(taken), (adjacent[i] & left).bit_count()
            if rank[0] == 3:
                return None
            if rank > best:
                best, z, banned = rank, i, taken
        for t in range(min(k+1, 3)):
            if t in banned:
                continue
            used[t] |= 1 << z
            found = extend(left ^ (1 << z), max(t+1, k))
            if found:
                return found
            used[t] ^= 1 << z
        return None

    return extend((1 << n)-1, 0)


def core(n, rng, no_triangle=False):
    pairs = list(combinations(range(n), 2))
    rng.shuffle(pairs)
    edges = set()
    adj = [set() for _ in range(n)]
    for i, j in pairs:
        common = adj[i] & adj[j]
        if len(common) >= 2 or (no_triangle and common):
            continue
        if common:
            v, = common
            if adj[v] & (adj[i] | adj[j]):
                continue
        edges.add((i, j))
        adj[i].add(j)
        adj[j].add(i)
        if len(edges) >= max(n, 6) and coloring(n, edges) is None:
            break
    else:
        return None
    candidates = sorted(edges)
    rng.shuffle(candidates)
    proof = {}
    for e in candidates:
        witness = coloring(n, edges-{e})
        if witness is None:
            edges.remove(e)
        else:
            proof[e] = witness
    vertices = sorted({v for edge in edges for v in edge})
    index = {v: i for i, v in enumerate(vertices)}
    witnesses = {(index[i], index[j]): tuple(p[k] for k in vertices)
                 for (i, j), p in proof.items()}
    result = wheels.Critical(o.graph(witnesses), witnesses)
    result.validate()
    return result


@lru_cache(128)
def draw(key, n, no_triangle=False):
    rng = Random(key)
    for _ in range(200):
        z = core(n, rng, no_triangle)
        if z:
            return z
    raise ValueError("no critical core")


def assemble(key, sizes, shift=False):
    """A shuffled composition. One public task never reuses another's named facts."""
    if not sizes or min(sizes) < 4 or sum(sizes)-len(sizes)+1 > 128:
        raise ValueError("assembly size")
    rng = Random(key)
    pieces = [draw(seed("piece", key, i), n) for i, n in enumerate(sizes)]
    while len(pieces) > 1:
        i = 0 if shift else rng.randrange(len(pieces)-1)
        a, b = pieces[i:i+2]
        if rng.randrange(2):
            a, b = b, a
        pieces[i:i+2] = [wheels.splice(a, b, rng, fork=shift)]
    x, = pieces
    x.validate()
    return o.shuffle(x.g, rng)
