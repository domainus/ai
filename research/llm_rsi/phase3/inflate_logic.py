"""Reduced ordered decision diagrams for all inventories at once."""

from collections import Counter
from functools import cache

from .inflate import apply, indices


class Functions:
    """Node 0 is false, 1 is true. A path reads species presence in fixed order."""

    def __init__(self, book):
        n = len(book)
        degree = Counter(i for row in book for q in row for i in indices(q))
        self.order = sorted(range(n), key=lambda j: -degree[j])
        self.table = [(n, 0, 0), (n, 1, 1)]
        self.lookup = {}
        self.var = tuple(self.join(self.order.index(j), 0, 1) for j in range(n))
        self.pair = cache(self._pair)
        self.minimal = cache(self._minimal)
        self.mass = cache(self._mass)

    def join(self, i, low, high):
        if low == high:
            return low
        key = i, low, high
        if key not in self.lookup:
            self.lookup[key] = len(self.table)
            self.table.append(key)
        return self.lookup[key]

    def _pair(self, a, b, both):
        if a == b:
            return a
        if a < 2:
            return b if a == int(both) else a
        i, l1, h1 = self.table[a]
        j, l2, h2 = self.table[b]
        if i < j:
            l2 = h2 = b
        if j < i:
            l1 = h1 = a
        low = self.pair(min(l1, l2), max(l1, l2), both)
        high = self.pair(min(h1, h2), max(h1, h2), both)
        return self.join(min(i, j), low, high)

    def combine(self, nodes, both):
        out = int(both)
        for p in sorted(set(nodes)):
            out = self.pair(min(out, p), max(out, p), both)
        return out

    def preimage(self, goals, inputs):
        return self.combine((self.combine((inputs[i] for i in indices(q)), True)
                             for q in goals), False)

    def _mass(self, p):
        if p < 2:
            return p
        i, l, r = self.table[p]
        return sum(self.mass(c) << (self.table[c][0] - i - 1) for c in (l, r))

    def count(self, p):
        return self.mass(p) << self.table[p][0]

    def _minimal(self, p):
        """Prime supports of a monotone function. Low implies high."""
        if p < 2:
            return (0,) if p else ()
        i, low, high = self.table[p]
        omit = self.minimal(low)
        bit = 1 << self.order[i]
        return omit + tuple(q | bit for q in self.minimal(high)
                            if not any(q & m == m for m in omit))

    def holds(self, p, mask):
        while p >= 2:
            i, low, high = self.table[p]
            p = high if mask >> self.order[i] & 1 else low
        return bool(p)


def iterate(f, book):
    levels = [f.var]
    while True:
        nxt = tuple(f.preimage(options, levels[-1]) for options in book)
        if nxt in levels:
            return levels, levels.index(nxt)
        levels.append(nxt)


def limited(f, first, limit):
    # Count exact heights. The final output set has no capacity constraint.
    levels = [f.combine(first, True)]
    while True:
        goals = [q for q in f.minimal(levels[-1]) if q.bit_count() <= limit]
        p = f.preimage(goals, first)
        if p in levels:
            return levels, levels.index(p)
        levels.append(p)


def plan(f, book, seed, levels, limit, h):
    if not 1 <= h <= len(levels) or not f.holds(levels[h-1], seed):
        raise ValueError("unreachable")
    if h == 1:
        return [(1 << len(book)) - 1]
    p = levels[h-2]
    goals = [q for q in f.minimal(p) if q.bit_count() <= limit]
    reachable = apply(book, seed)
    subset = min((q for q in goals if reachable & q == q), key=lambda q: (q.bit_count(), q))
    return [subset, *plan(f, book, subset, levels, limit, h-1)]
