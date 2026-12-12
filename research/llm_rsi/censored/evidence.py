"""Censored observations. Only the grader receives the correct residue."""

from operator import index

import numpy as np

from .routing import LABELS

integers = np.frompyfunc(index, 1, 1)
UNIT, FLOOR = 1 << 28, 1 << 18


def prior(guess):
    return np.where(guess[:, None] == LABELS, 8, 1).astype(object)


def grid(weights, g):
    """Each row has an arbitrary-precision integer likelihood for every residue."""
    g = index(g)
    if not 0 <= g <= 6 or weights.dtype != object or weights.ndim != 2 or weights.shape[1] != 8:
        raise ValueError("weight layout or visit")
    # Object layout alone can conceal fixed-width numpy scalars.
    weights = integers(weights)
    total = weights.sum(1)
    if np.any(weights < 0) or np.any(total <= 0):
        raise ValueError("impossible posterior")
    size = UNIT*max(1, g)**2
    scaled = ((size-8*FLOOR)*weights//total[:, None]).astype(np.int64)
    scaled += FLOOR
    scaled[np.arange(len(weights)), weights.argmax(1)] += size-scaled.sum(1)
    return scaled


def bonus(arm, g):
    if not 1 <= index(g) <= 6:
        raise ValueError("invalid visit")
    return 4+(6 if arm == "fast" else 5)*(index(g)-1)


def judge(arm, g, state, truth, favorite, stream):
    if arm == "perfect":
        return state == truth[:, None], {}
    coin = stream.integers(10+bonus(arm, g), size=len(state), dtype=np.uint8)
    z = np.where(coin < 8, coin, np.where(coin < 10, truth, favorite))
    return state == z[:, None], dict(coin=coin)


def observe(arm, state, passed):
    """Return the residual cell even when it is censored and a filter skips it."""
    included = np.zeros(state.shape, bool)
    np.put_along_axis(included, state, True, axis=1)
    complete = included.sum(1) >= 7
    hit = passed.any(1)
    first = state[np.arange(len(state)), passed.argmax(1)]
    cell = np.where(hit[:, None], first[:, None] == LABELS, ~included)
    if (not np.array_equal(passed, hit[:, None] & (state == first[:, None]))
            or not cell.any(1).all()):
        raise ValueError("inconsistent suggestion indicators")
    kept = np.ones(len(state), bool)
    if arm in ("complete", "iid_complete", "stranded"):
        kept = complete
    elif arm in ("accept", "accept_reveal"):
        kept = hit
    elif arm == "gradient":
        kept[:] = False
    return cell, kept, complete


def factors(arm, g, cell, kept, favorite):
    if arm == "perfect":
        return cell.astype(np.uint8)
    included = cell[np.arange(len(cell)), favorite]
    base = cell.sum(1)+bonus(arm, g)*included
    return np.where(kept[:, None], base[:, None]+2*cell, 1).astype(np.uint8)


def update(arm, g, weights, rows, state, passed, favorite):
    cell, kept, complete = observe(arm, state, passed)
    after = integers(weights)
    np.multiply.at(after, rows, factors(arm, g, cell, kept, favorite))
    return after, dict(cell=cell, kept=kept, complete=complete)
