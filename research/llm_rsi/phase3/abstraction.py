"""One credit learner over source code and over its own binary field selectors."""

import numpy as np

from .domain import FEATURES, GATES

N, BITS = 6, 5
MASKS = 1 << BITS
WHOLE = (MASKS-1,)*N


def source(solver):
    return [(i, FEATURES.index(term[2]), int(term[0] == "+"), int(term[1]), GATES.index(term[3]))
            for i, term in enumerate(solver[6:])]


def symbolic(rule):
    return [tuple((m >> j) & 1 for j in range(BITS)) for m in rule]


def rank(counts):
    """Center outcomes inside each comparison, counting a win minus a loss."""
    x = np.asarray(counts, dtype=np.int64)
    if x.ndim != 2:
        raise ValueError("grouped scores")
    return np.sign(x[:, :, None]-x[:, None, :]).sum(2)


def encode(x):
    """Pack five four-bit category labels into an integer."""
    v = np.asarray(x, dtype=np.int64)
    if v.shape[-2:] != (N, BITS) or not ((v >= 0) & (v < 16)).all():
        raise ValueError("invalid source fields")
    return v @ (1 << (4*np.arange(BITS)))


FIELDS = np.asarray([sum(15 << (4*j) for j in range(BITS) if m >> j & 1)
                     for m in range(MASKS)])


def views(data, score, offers, active=range(1, MASKS)):
    """Return one shared per-mask credit store. Each rule uses only its six rows."""
    x, y, z = encode(data), rank(score), encode(offers)
    if x.shape != (*y.shape, N) or z.ndim != 2:
        raise ValueError("unaligned examples")
    result = np.zeros((MASKS, len(z)), dtype=np.int64)
    for m in active:
        if not 1 <= m < MASKS:
            raise ValueError("invalid view")
        keys, ids = np.unique((x & FIELDS[m]).ravel(), return_inverse=True)
        totals = np.zeros(len(keys)+1, dtype=np.int64)
        np.add.at(totals, ids.reshape(x.shape), y[..., None])
        asked = z & FIELDS[m]
        ids = keys.searchsorted(asked)
        valid = (ids < len(keys)) & (keys[ids.clip(max=len(keys)-1)] == asked)
        result[m] = totals[np.where(valid, ids, -1)].sum(-1)
    return result


def predict(rule, scores):
    if len(rule) != N or any(not 1 <= m < MASKS for m in rule):
        raise ValueError("program")
    return scores[list(rule)].sum(0)
