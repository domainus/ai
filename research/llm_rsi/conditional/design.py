"""Private integer credit conditioned on the proposed residues and committed grades."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, SEARCH, SFT, WARM
from ..parity import design as previous
from ..signed.design import BATCH
from ..temporal.design import additive
from .credit import draw

K, SEEDS = 6, tuple(range(1401, 1417))
CANDIDATE, FAMILY = "down", 125
PROJECTED = (CANDIDATE, "up", "symmetric", "signed", "quota", "switch", "down90",
             "up90", "signed90", "switch90", "static", "frozen", "perfect")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))
UNIT = ("signed", "signed90", "gradient")


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown policy")


def prior(arm):
    scores = np.zeros((40, 8), np.int64)
    scores[np.arange(40), additive(np.arange(24, 64))] = 90 if arm.endswith("90") else 180
    return scores


def judge(arm, g, ids, valid, state, grades, order):
    if arm not in ARMS or arm in SFT or not 1 <= g <= K:
        raise ValueError("unknown grader or visit")
    return previous.judge("perfect" if arm == "perfect" else "signed", g, ids, valid, state, grades, order)


def allocate(arm, ids, state, passed, history, stream, order):
    if arm in UNIT or arm == "quota":
        return previous.allocate("quota" if arm == "quota" else "signed", ids, stream, order)
    if arm not in PROJECTED:
        raise ValueError("unknown allocation")
    rule = "down" if arm in ("frozen", "static", "perfect") else arm.removesuffix("90")
    residue = (ids.astype(np.int64)-24)[:, None]*8+state
    group = (2*residue+passed).ravel()
    counts = np.bincount(group, minlength=640)
    no, yes = counts.reshape(40, 8, 2).transpose(2, 0, 1)
    y, coin = draw(rule, yes, no, stream, history)
    # Independent relative ranks inside each (input, residue, sign) group.
    keys = np.empty(state.shape, np.uint8)
    for token in range(24, 64):
        ix = np.flatnonzero(ids == token)
        keys[ix] = order.permutation(8*len(ix)).reshape(-1, 8)
    by_priority = np.lexsort((keys.ravel(), group))
    start = counts.cumsum()-counts
    rank = np.empty_like(group)
    rank[by_priority] = np.arange(group.size)-start[group[by_priority]]
    delta = y.ravel()[residue]
    change = (rank.reshape(state.shape) < np.abs(delta))*np.sign(delta)
    weights = 1+np.where(passed, change, -change)
    return weights.astype(np.uint8), dict(credit_coin=coin, credit_order=keys)


evidence = previous.evidence
