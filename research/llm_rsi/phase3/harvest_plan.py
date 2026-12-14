"""Exact grouping under two conditional laws, and finite-panel anonymous tests."""

from math import comb

import numpy as np


def plan(p, replies, eps, cap=4, *, robust=False, penalty=2.):
    """Return a flat list of row ids, transaction widths and expected net credit."""
    p = np.asarray(p, dtype=float)
    if (p.ndim != 1 or not np.all((0 <= p) & (p <= 1)) or
            not 1 <= replies <= len(p) or not 1 <= cap <= len(p) or
            not 0 <= eps < .5 or not 0 <= penalty < np.inf):
        raise ValueError("invalid grouping problem")
    order = np.argsort(-p, kind="stable")[:replies * cap]
    n = len(order)
    pos = np.arange(n + 1)
    width = np.arange(1, cap + 1)
    end = pos[:, None] + width
    cut = np.minimum(end, n)
    batch = p[order][cut - 1]
    errors = (1 - batch).cumsum(axis=1)
    joint = np.maximum(1 - errors, 0.) if robust else batch.cumprod(axis=1)
    net = width * (1 - 2 * eps) * joint + eps * (width - (1 + penalty) * errors)
    net[end > n] = -np.inf

    # Exactly r replies from every sorted suffix. Unaffordable suffixes stay at -inf.
    value = np.zeros(n + 1)
    path = []
    for _ in range(replies):
        nxt = net + value[cut]
        best = nxt.argmax(axis=1)
        value = nxt[pos, best]
        path.append(best + 1)
    sizes, j = [], 0
    for pick in reversed(path):
        sizes.append(pick[j])
        j += pick[j]
    return order[:j], np.array(sizes), float(value[0])


def intact(n, right, width):
    """Whole, correct rows per bit before independent reply loss, random disjoint sets."""
    if not 0 <= right <= n or not 1 <= width <= n:
        raise ValueError("invalid urn")
    return width * comb(right, width) / comb(n, width)


def best(n, right, cap=4):
    """Use the shorter width at equality."""
    if not 0 <= right <= n or not 1 <= cap <= n:
        raise ValueError("invalid pool")
    return max(1, min(cap, 1 + (right - 1) // (n + 1 - right)))
