"""Two-sided, delete-relaxed feasibility tests for tight routing."""
from collections import defaultdict
from itertools import combinations


def events(grid, s):
    """Facts index (token's original site, current site). Skip immobile tokens."""
    ids, along = {}, defaultdict(list)
    for i, g in enumerate(s):
        if i == g:
            continue
        d = grid.dist
        positions = [u for u in grid.home if s[u] != u and d[i][u] + d[u][g] == d[i][g]]
        for u in positions:
            ids[i, u] = len(ids)
        for u in positions:
            for v in grid.near[u]:
                if (i, v) in ids and d[v][g] < d[u][g]:
                    along[u, v].append((ids[i, u], ids[i, v]))
    possible = [(a, b, c, d) for (u, v), left in along.items() if u < v
                for a, c in left for b, d in along.get((v, u), ())]
    first = tuple(k for (i, u), k in ids.items() if i == u)
    last = tuple(k for (i, u), k in ids.items() if s[i] == u)
    return tuple(ids), first, last, possible


def unary(size, start, ops):
    seen = set(start)
    while True:
        before = len(seen)
        for a, b, c, d in ops:
            if a in seen and b in seen:
                seen.update((c, d))
        if len(seen) == before:
            return lambda a, b: a in seen and b in seen


def pairs(size, start, ops):
    """Row i is the set of facts reachable jointly with i, including i."""
    initial = sum(1 << i for i in start)
    rows = [0] * size
    for i in start:
        rows[i] = initial
    while True:
        changed = False
        for a, b, c, d in ops:
            if not rows[a] >> b & 1:
                continue
            keep = (rows[a] & rows[b]) & ~((1 << a) | (1 << b))
            extra = keep & ~(rows[c] & rows[d])
            if not extra and rows[c] >> d & 1:
                continue
            changed = True
            out = (1 << c) | (1 << d)
            rows[c] |= keep | out
            rows[d] |= keep | out
            while extra:
                bit = extra & -extra
                rows[bit.bit_length() - 1] |= out
                extra ^= bit
        if not changed:
            return lambda a, b: bool(rows[a] >> b & 1)


def narrow(problem, close=pairs):
    """Return surviving events, or None for a refutation. Empty target succeeds."""
    facts, start, end, ops = problem
    while True:
        before = len(ops)
        for source, goal in ((start, end), (end, start)):
            has = close(len(facts), source, ops)
            if any(not has(i, i) for i in goal) or any(not has(i, j) for i, j in combinations(goal, 2)):
                return None
            ops = [(c, d, a, b) for a, b, c, d in ops if has(a, b)]
        if len(ops) == before:
            return ops


def supports(items, limit):
    """All nonempty checks up to the given width."""
    for k in range(1, min(len(items), limit) + 1):
        for t in combinations(items, k):
            yield frozenset(t)


def joint(size, start, ops, width):
    """Simple reference implementation, including widths above two."""
    if width < 1:
        raise ValueError("positive width required")
    reached = set(supports(start, width))
    while True:
        before = len(reached)
        for a, b, c, d in ops:
            pre, post = frozenset((a, b)), frozenset((c, d))
            if not all(t in reached for t in supports(pre, width)):
                continue
            keep = [t for t in reached if len(t) < width and not pre & t]
            for t in keep + [frozenset()]:
                if all(u in reached for u in supports(pre | t, width)):
                    reached.update(supports(t | post, width))
        if len(reached) == before:
            return reached


def check_width(problem, width):
    facts, start, end, ops = problem
    while True:
        before = len(ops)
        for source, goal in ((start, end), (end, start)):
            reached = joint(len(facts), source, ops, width)
            if any(t not in reached for t in supports(goal, width)):
                return False
            ops = [(c, d, a, b) for a, b, c, d in ops
                   if all(t in reached for t in supports((a, b), width))]
        if len(ops) == before:
            return True
