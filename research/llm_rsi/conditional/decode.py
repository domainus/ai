"""Reconstruct the conditional lottery by exact inverse CDF, independently of credit.py."""

from fractions import Fraction as Q
from functools import cache

import numpy as np

from ..policy import rng
from ..prepare import require
from .law import skew


@cache
def intervals(yes, no, symmetric):
    s, r = yes-no, min(yes, no)
    d = max(0, (yes+no)**2-8*s*s)
    law = skew("symmetric" if symmetric else "down", r, Q(d, 32))
    k = r+d//(32*r) if r else 0
    den = max(1, 64*r*r if symmetric else 32*k*(k+1))
    cuts = []
    total = 0
    for y, p in sorted(law.items()):
        total += den*p
        require(total.denominator == 1, "ticket granularity")
        cuts.append((int(total), y))
    require(total == den, "incomplete lottery")
    return den, tuple(cuts)


def deltas(arm, yes, no, previous, stream):
    choices = [intervals(p, m, arm == "symmetric") for p, m in zip(yes.ravel().tolist(), no.ravel().tolist())]
    high = np.array([a for a, _ in choices], np.int64).reshape(40, 8)
    tickets = stream.integers(high)
    values = [next(y for end, y in bins if ticket < end)
              for ticket, (_, bins) in zip(tickets.flat, choices, strict=True)]
    delta = np.array(values, np.int64).reshape(40, 8)
    if arm in ("up", "up90"):
        delta *= -1
    elif arm in ("switch", "switch90"):
        cutoff = np.sort(previous, axis=1)[:, -2]+105
        delta[previous < cutoff[:, None]] *= -1
    else:
        require(arm in ("down", "down90", "symmetric", "static", "frozen", "perfect"), "credit rule")
    return tickets, delta


def private(data, stats, ids, passed, previous):
    arm, seed, g = stats["arm"], stats["seed"], stats["g"]
    state = data["tokens"][..., 0] % 8
    unit = arm in ("signed", "signed90", "gradient")
    expected = set()
    weights = np.ones_like(state, dtype=np.uint8)
    delta = coins = None
    if not unit and arm != "quota":
        counts = np.zeros((40, 8, 2), int)
        np.add.at(counts, (ids[:, None]-24, state, passed.astype(int)), 1)
        coins, delta = deltas(arm, counts[:, :, 1], counts[:, :, 0], previous, rng("c15-weight", seed, g))
        expected.add("credit_coin")
        require(np.array_equal(data["credit_coin"], coins) and data["credit_coin"].dtype == coins.dtype,
                "private coins")
    if not unit:
        expected.add("credit_order")
        stream = rng("c15-weight-order", seed, g)
        for i in range(40):
            mask = ids == 24+i
            keys = stream.permutation(8*mask.sum())
            require(np.array_equal(data["credit_order"][mask].ravel(), keys), "private order")
            if arm == "quota":
                w = 8*(keys%8 == 0)
            else:
                # Visit slots in priority order and count occurrences of each signed residue.
                label = (state[mask]+8*passed[mask]).ravel()
                by_priority = np.empty_like(label)
                by_priority[keys] = label
                rank = (by_priority[:, None] == np.arange(16)).cumsum(0)[keys, label]
                y = delta[i, label % 8]
                w = 1+(rank <= np.abs(y))*np.sign(y)*np.where(label < 8, -1, 1)
            weights[mask] = w.reshape(-1, 8)
    require(expected == {"credit_coin", "credit_order"} & data.keys()
            and stats["weight_draws"] == (0 if coins is None else coins.size)
            and stats["weight_order_slots"] == (0 if unit else weights.size), "weight randomness")
    require(data["credit"].dtype == np.uint8 and np.array_equal(data["credit"], weights)
            and stats["total_weight"] == weights.sum() == weights.size
            and stats["nonzero_weights"] == np.count_nonzero(weights), "allocated credits")
    return weights
