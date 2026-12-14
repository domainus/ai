"""Exact size losses along a program, relative to two owners per output."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Exchange:
    index: int
    remove: frozenset
    add: frozenset
    rivals: tuple


@dataclass
class Merge:
    cover: tuple
    losses: list
    edges: dict
    matched: dict


def owners(rows, a, b):
    """Fix all shared pairs. Else keep the first pair each program uses."""
    pa = {p:i for i,p in enumerate(a)}
    pb = {p:i for i,p in enumerate(b)}
    if len(pa)!=len(a) or len(pb)!=len(b):
        raise ValueError("repeated pair")
    shared = pa.keys() & pb.keys()
    edges = {p:[] for p in a if p not in shared}
    for row in rows:
        if not shared.isdisjoint(row):
            continue
        p = min((p for p in row if p in pa), key=pa.__getitem__)
        q = min((q for q in row if q in pb), key=pb.__getitem__)
        edges[p].append(q)
    return edges


def extend(root, edges, match):
    """Augment the suffix matching or return a tight witness for one loss."""
    left = {root:None}
    right = {}
    queue = [root]
    for p in queue:
        for q in edges[p]:
            if q in right:
                continue
            right[q] = p
            if q not in match:
                while q is not None:
                    u = right[q]
                    match[q] = u
                    q = left[u]
                return None
            u = match[q]
            if u not in left:
                left[u] = q
                queue.append(u)
    return frozenset(left), frozenset(right)


def combine(rows, a, b):
    edges = owners(rows,a,b)
    matched, losses = {}, []
    drop, add = set(), set()
    for i in reversed(range(len(a))):
        p = a[i]
        if p not in edges:
            continue
        witness = extend(p,edges,matched)
        if witness is not None:
            left,right = witness
            losses.append(Exchange(i,left,right,tuple(edges[p])))
            drop.update(left)
            add.update(right)
    cover = tuple(p for p in a if p not in drop) + tuple(q for q in b if q in add)
    if len(cover)!=len(a)-len(losses) or len(cover)!=len(a)-len(edges)+len(matched):
        raise ArithmeticError("primal and dual disagree")
    return Merge(cover,losses[::-1],edges,matched)
