"""Acquisition and exact posterior updates. No access to the public label table."""

from operator import index

import numpy as np

from ..censored.evidence import grid, integers, observe
from ..censored.routing import LABELS
from .cover import cover
from .design import PROJECTED, route
from .matching import matching


def bonus(g):
    if not 1 <= index(g) <= 6:
        raise ValueError("invalid visit")
    return 4+30*(index(g)-1)


def judge(arm, g, actions, truth, favorite, stream):
    if arm == "perfect":
        return actions == truth[:, None], {}
    coin = stream.integers(10+bonus(g), size=len(actions), dtype=np.uint8)
    z = np.where(coin < 8, coin, np.where(coin < 10, truth, favorite))
    return actions == z[:, None], dict(coin=coin)


def prior(operators):
    guess = (operators[:, None]+LABELS+1) % 8
    return (1+3*(guess[..., None] == LABELS)).astype(object)


def student(arm, prior, history, g):
    """Joint permanent marginals or their independent-row control."""
    if arm not in PROJECTED and arm != "gradient":
        raise ValueError("unregistered student")
    if arm == "separate" or g == 0:
        row = np.where(prior == 4, 400104, 58095).astype(object)*history
    else:
        row = matching(prior*history)
    return grid(row.reshape(-1, 8), g)


def policy(arm, prior, history, post, g):
    """Return one row per operator and input, or None for a native Transformer."""
    if route(arm, g) == "native":
        return None
    if arm in ("joint", "iid_gate", "reveal_gate"):
        return post
    if arm == "local_gate":
        return student("separate", prior, history, g-1)
    if arm == "cover":
        return cover(post)
    p = post.reshape(prior.shape)
    if arm == "confirm":
        h = p.argmax(2)
    elif arm == "static":
        h = prior.argmax(2)
    elif arm == "low":
        h = p.argmin(2)
    elif arm == "blank":
        h = np.broadcast_to(p[:, :1].argmax(2), p.shape[:2])
    else:
        h = (p+p[:, :1]).argmin(2)
    return (7+8*(h.reshape(-1, 1) == LABELS))*(1 << 22)


def update(arm, g, history, rows, actions, scores, favorite):
    if arm not in PROJECTED and arm != "gradient":
        raise ValueError("unregistered update")
    if (rows % 8 == 0).any() or rows.min() < 0 or rows.max() >= history.size//8:
        raise ValueError("ungraded input")
    rule = "complete" if arm.endswith("_gate") else "accept" if arm == "pass" else arm
    cell, kept, complete = observe(rule, actions, scores)
    if arm == "perfect":
        terms = cell.astype(np.uint8)
    else:
        base = cell.sum(1)+bonus(g)*cell[np.arange(len(cell)), favorite]
        terms = np.where(kept[:, None], base[:, None]+2*cell, 1).astype(np.uint8)
    after = integers(history)
    np.multiply.at(after.reshape(-1, 8), rows, terms)
    common = np.gcd.reduce(after, axis=2, keepdims=True)
    if (common <= 0).any():
        raise ValueError("inconsistent evidence")
    after //= common
    return after, dict(cell=cell, kept=kept, complete=complete)
