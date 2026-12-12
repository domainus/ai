"""Exact two-pass permanent derivatives for the row marginals of a random bijection."""

from functools import cache
from itertools import combinations
from operator import index

import numpy as np

Q = 8
as_int = np.frompyfunc(index, 1, 1)


@cache
def graph(q):
    """All additions of a free column to a prefix set, grouped by row."""
    sets = [[sum(1 << j for j in group) for group in combinations(range(q), size)]
            for size in range(q+1)]
    addr = {s: i for layer in sets for i, s in enumerate(layer)}
    full = (1 << q)-1
    layers = []
    for i in range(q):
        # Incoming arcs group by target subset. Edge masses group by chosen column.
        incoming = [(addr[s ^ (1 << j)], j) for s in sets[i+1] for j in range(q) if s & (1 << j)]
        arcs = [(addr[s], addr[full ^ s ^ (1 << j)]) for j in range(q) for s in sets[i] if not s & (1 << j)]
        layers.append((np.asarray(incoming).reshape(len(sets[i+1]), -1, 2),
               np.asarray(arcs).reshape(q, -1, 2)))
    for layer in layers:
        for links in layer:
            links.flags.writeable = False
    return tuple(layers)


def prefixes(w, levels):
    values = [np.full((len(w), 1), 1, dtype=object)]
    for i, (incoming, _) in enumerate(levels):
        a = values[-1][:, incoming[..., 0]]
        b = w[:, i, incoming[..., 1]]
        values.append((a*b).sum(-1))
    return values


def matching(weights):
    """Nonnegative integer edge weights. Return unnormalized assignment counts."""
    if weights.ndim != 3 or not len(weights) or weights.shape[1] != weights.shape[2]:
        raise ValueError("expected a batch of square weight matrices")
    q = weights.shape[1]
    if not 1 <= q <= Q:
        raise ValueError("only 1 to 8 labels")
    w = as_int(weights)
    if np.any(w < 0):
        raise ValueError("negative edge")
    levels = graph(q)
    left = prefixes(w, levels)
    right = prefixes(w[:, ::-1], levels)
    z = left[-1]
    if np.any(z <= 0) or not np.array_equal(z, right[-1]):
        raise ValueError("no feasible matching")
    out = np.empty_like(w)
    for i, (_, arc) in enumerate(levels):
        ways = left[i][:, arc[..., 0]]*right[q-i-1][:, arc[..., 1]]
        out[:, i] = w[:, i]*ways.sum(-1)
    if not ((out.sum(1) == z).all() and (out.sum(2) == z).all()):
        raise ArithmeticError("unequal matching totals")
    return out
