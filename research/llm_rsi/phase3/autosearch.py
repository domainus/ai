"""One bounded optimizer for solver programs and for its own next revision."""

from random import Random

import numpy as np

from .domain import seed

BITS = 6
COUNT = 1 << BITS
FLAT = ("random",)*BITS
MIXED = ("spread", "spread", "linear", "near", "linear", "local")
OPS = ("random", "spread", "near", "invert", "linear", "local", "pairs", "vote")
POINTS = np.arange(COUNT)
SIGN = 2*((POINTS[:, None] >> np.arange(BITS)) & 1)-1
DIST = (BITS-SIGN @ SIGN.T)//2


def combine(a, b, mask):
    """One binary switch per instruction, repeated across both halves of a solver."""
    if len(a) != len(b) or len(a) not in (BITS, 2*BITS) or not 0 <= mask < COUNT:
        raise ValueError("revision")
    return tuple(y if mask >> (j % BITS) & 1 else x
                 for j, (x, y) in enumerate(zip(a, b, strict=True)))


def alternatives(key, parent):
    rng = Random(seed("revision", key))
    return tuple(rng.choice([v for v in OPS if v != x]) for x in parent)


def orders(key):
    return np.random.default_rng(seed("orders", key)).random((BITS, COUNT)).argsort(-1)


def priority(op, tried, rewards):
    """Acquisition scores use only order and equalities of observed rewards."""
    d = DIST[tried]
    best = int(np.argmax(rewards))
    if op == "random":
        return np.zeros(COUNT, dtype=int)
    if op == "spread":
        return d.min(0)
    if op == "near":
        return -d[best]
    if op == "invert":
        return d[rewards.argmin()]
    rank = np.sign(rewards[:, None]-rewards).sum(-1)
    similarity = BITS-2*d
    if op == "linear":
        return rank @ similarity
    if op == "pairs":
        return rank @ (similarity**2-BITS)
    if op == "local":
        return rank @ (1 << (BITS-d))
    if op == "vote":
        return (rank > 0).astype(int) @ similarity
    raise ValueError("unknown search instruction")


def search(rule, order, evaluate):
    """Exactly seven paid queries, including the incumbent. First wins ties."""
    if len(rule) != BITS:
        raise ValueError("instructions")
    points, values = [0], [int(evaluate(0))]
    for op, tie in zip(rule, order, strict=True):
        scores = priority(op, points, np.asarray(values))
        scores[points] = scores.min()-1
        nxt = int(tie[scores[tie].argmax()])
        if nxt in points:
            raise ValueError("repeated query")
        points.append(nxt)
        values.append(int(evaluate(nxt)))
    return dict(points=points, values=values, best=points[values.index(max(values))])
