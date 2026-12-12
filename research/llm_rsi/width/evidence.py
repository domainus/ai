"""Grader simulation and a separate conditional update. No truth in the student."""

import numpy as np

from ..censored.evidence import grid, integers
from ..permutation.matching import matching
from .design import BIT, POP, PROJECTED, route
from .routing import priority


def initial(n):
    return np.ones((n, 8, 8), dtype=object)


def student(arm, guess, history, g):
    if arm not in (*PROJECTED, "gradient") or history.shape != (len(guess), 8, 8):
        raise ValueError("unknown learner or weight layout")
    raw = history if g == 0 or arm in ("separate", "gradient") else matching(history)
    order = priority(guess)
    by_rank = np.take_along_axis(raw.reshape(-1, 8), order, axis=1)
    post = np.empty(order.shape, np.int64)
    np.put_along_axis(post, order, grid(by_rank, g), axis=1)
    return post


def masks(query, actions):
    if actions.dtype != np.uint8 or actions.ndim != 1 or actions.size != query.widths.sum() or (actions >= 8).any():
        raise ValueError("flat proposal layout")
    support = np.bitwise_or.reduceat(BIT[actions], query.starts)
    off = np.where(support & BIT[query.h], ~BIT[query.h], support)
    return support, off


def judge(arm, g, query, actions, truth, guess, stream):
    """Only this simulation receives a true output for each exposed query."""
    if truth.shape != query.h.shape or truth.dtype != np.uint8 or (truth >= 8).any():
        raise ValueError("invalid grader target")
    if arm == "perfect":
        return actions == truth[query.index], {}
    _, off = masks(query, actions)
    l = POP[off].astype(np.int32)
    k = l+2*((off & BIT[truth]) != 0)
    base = 30+(g-1)*(150 if arm == "fast" else 30)
    # The 2520 factor is lcm(1,...,9). Put J first, so membership in J
    # is identical at fixed randomness for every counterfactual truth.
    total = base*2520
    coin = stream.integers(total, size=len(k), dtype=np.int32)
    order = guess[query.rows//8]
    outside = (off[:, None] & BIT[order]) == 0
    order = np.take_along_axis(order, np.argsort(outside, axis=1, kind="stable"), 1)
    unit = ((l+2)*(2520//k))[:, None]
    mass = unit*(1+2*(order == truth[:, None]))+(total-10*unit)*(order == query.h[:, None])
    rank = (coin[:, None] >= mass.cumsum(1)).sum(1)
    z = order[np.arange(len(k)), rank]
    return actions == z[query.index], {"coin": coin}


def observe(query, actions, passed):
    support, off = masks(query, actions)
    if passed.dtype != bool or passed.shape != actions.shape:
        raise ValueError("grade layout")
    yes = np.bitwise_or.reduceat(BIT[actions]*passed, query.starts)
    cell = np.where(yes, yes, ~support)
    if ((POP[yes] > 1).any() or not cell.all()
            or not np.array_equal(passed, BIT[actions] == yes[query.index])):
        raise ValueError("inconsistent equality bits")
    return cell, off, yes != 0, POP[support] >= 7


def update(arm, g, history, query, actions, passed):
    route(arm, g)
    if history.dtype != object or history.ndim != 3 or history.shape[1:] != (8, 8):
        raise ValueError("edge layout")
    cell, off, hit, complete = observe(query, actions, passed)
    skipped = (cell & BIT[query.h]) != 0
    keep = ~skipped
    if arm == "accept":
        keep &= hit
    if arm == "gradient":
        keep[:] = False
    if arm in ("nominal", "perfect"):
        keep[:] = True
    rows = query.rows[keep]
    if ((query.rows % 8 == 0) | (query.rows < 0) | (query.rows >= history.size//8)).any():
        raise ValueError("ungraded input")
    chosen = cell[keep, None]
    inside = (chosen & BIT) != 0
    if arm == "perfect":
        weights = inside.astype(np.int64)
    elif arm == "nominal":
        base = POP[chosen]+(30*g-10)*skipped[keep, None]
        weights = base+2*inside
    else:
        # Multiply each likelihood by the common positive l(l+2).
        eligible = off[keep, None]
        weights = (POP[chosen]+2*inside)*(POP[eligible]+2*((eligible & BIT) == 0))
    after = np.ascontiguousarray(integers(history))
    np.multiply.at(after.reshape(-1, 8), rows, weights)
    common = np.gcd.reduce(after, axis=2, keepdims=True)
    if (common <= 0).any():
        raise ValueError("inconsistent evidence")
    after //= common
    return after, dict(cell=cell, kept=keep, complete=complete, event=~skipped, hit=hit)
