"""Public grade dependence and fresh private credit on each input and visit."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, SEARCH, SFT, WARM
from ..signed.design import BATCH
from ..temporal.design import additive

K, SEEDS = 6, tuple(range(1301, 1317))
CANDIDATE, FAMILY = "quota", 120
PROJECTED = (CANDIDATE, "signed", "slate", "shuffle", "drop", "quota75", "signed75",
             "fresh", "fresh_quota", "static", "frozen", "perfect")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))
PRIOR = 120
QUOTA = (CANDIDATE, "quota75", "fresh_quota", "static", "frozen", "perfect")


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown policy")


def prior(arm):
    scores = np.zeros((40, 8), np.int64)
    scores[np.arange(40), additive(np.arange(24, 64))] = 75 if arm.endswith("75") else PRIOR
    return scores


def judge(arm, g, ids, valid, state, grades, order):
    """A random pass count per residue, then a uniform subset of its copies."""
    if arm == "perfect":
        return valid.copy(), {}
    if not 1 <= g <= K or arm not in ARMS or arm in SFT:
        raise ValueError("unknown grader or visit")
    den = 32*(g+5)
    rates = np.where(valid, 28*(g+5), np.where(state == additive(ids)[:, None], den//2+8, g+5))
    coins = grades.integers(den, size=state.shape, dtype=np.uint16)
    if arm in ("fresh", "fresh_quota"):
        return coins < rates, dict(coin=coins, rate=rates)
    keys = order.permuted(np.broadcast_to(np.arange(8, dtype=np.uint8), state.shape), axis=1)
    copies = state[:, :, None] == state[:, None, :]
    before = keys[:, None, :] < keys[:, :, None]
    ranks = (copies & before).sum(-1)
    count = (copies.sum(-1)*rates+np.take_along_axis(coins, state, axis=1))//den
    return ranks < count, dict(coin=coins, rate=rates, order=keys)


def allocate(arm, ids, stream, order):
    """Assign slot weights without access to grades, states or truth."""
    shape = (len(ids), 8)
    if arm in ("signed", "signed75", "fresh", "gradient"):
        return np.ones(shape, np.uint8), {}
    extra = {}
    if arm in ("drop", "slate", "shuffle"):
        coins = stream.integers(8, size=shape if arm == "drop" else (len(ids), 1), dtype=np.uint8)
        extra["credit_coin"] = coins
        mask = np.broadcast_to(coins == 0, shape).copy()
    elif arm in QUOTA:
        mask = np.zeros(shape, bool)
        mask[:, 0] = True
    else:
        raise ValueError("unknown allocation")
    if arm in QUOTA or arm == "shuffle":
        keys = np.empty(shape, np.uint8)
        for token in range(24, 64):
            ix = np.flatnonzero(ids == token)
            permutation = order.permutation(8*len(ix)).reshape(-1, 8)
            mask[ix] = mask[ix].ravel()[permutation]
            keys[ix] = permutation
        extra["credit_order"] = keys
    return mask.astype(np.uint8)*8, extra


def evidence(row, state, passed, weights):
    change = np.zeros((40, 8), np.int64)
    np.add.at(change, (row[:, None], state), weights*(2*passed.astype(np.int64)-1))
    return change
