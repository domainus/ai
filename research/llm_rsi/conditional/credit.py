"""Integer sampling for private credit, conditional on each group's signed counts."""

import numpy as np


def thresholds(yes, no, symmetric):
    """Return two cumulative integer thresholds and the exclusive upper ticket bound."""
    r = np.minimum(yes, no)
    # d = 32 * variance(Y).
    d = np.maximum(0, (yes+no)**2-8*(yes-no)**2)
    if symmetric:
        den = np.maximum(1, 64*r*r)
        return -r, np.zeros_like(r), r, d, den-d, den
    u = d//np.maximum(1, 32*r)
    den = np.maximum(1, 32*(r+u)*(r+u+1))
    left = d+32*u*(u+1)
    right = (d-32*r*u)*(r+u)
    return -r, u, u+1, left, den-right, den


def draw(rule, yes, no, stream, history=None):
    yes, no = np.asarray(yes, np.int64), np.asarray(no, np.int64)
    if yes.shape != no.shape or np.any((yes < 0) | (no < 0) | (yes+no > 184)):
        raise ValueError("invalid counts")
    a, b, c, left, mid, den = thresholds(yes, no, rule == "symmetric")
    coin = stream.integers(den)
    y = np.where(coin < left, a, np.where(coin < mid, b, c))
    if rule == "switch":
        if history is None or history.shape != yes.shape or history.shape[-1] != 8:
            raise ValueError("eight pre-visit scores required")
        second = np.partition(history, -2, axis=-1)[..., -2:-1]
        y = np.where(history-second >= 105, y, -y)
    elif rule == "up":
        y = -y
    elif rule not in ("down", "symmetric"):
        raise ValueError("unknown direction")
    return y, coin
