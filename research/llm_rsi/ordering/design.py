"""Decide the order using only grader settings and exogenous draws."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, SEARCH, SFT, WARM

K, SEEDS = 6, tuple(range(1001, 1017))
CANDIDATE, FAMILY = "prefix", 100
FORECAST_ARMS = (CANDIDATE, "block", "shuffle", "fold", "priority")
PROJECTED = (*FORECAST_ARMS, "adaptive", "frozen", "perfect")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))
BATCH = 22 + np.arange(40) % 2


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown policy")


def place(slot):
    """Candidate zero occupies slot i. Preserve the order of candidates 1…7."""
    j = np.arange(8, dtype=np.uint8)
    i = slot[:, None]
    return np.where(j == i, 0, j+(j < i)).astype(np.uint8)


def slots(arm, minority, offset, g=1, count=INITIAL_COUNT, mode=None):
    if arm not in (*PROJECTED, "gradient") or not 1 <= g <= K or not 0 <= count <= 900:
        raise ValueError("unregistered order")
    early = offset % 2
    if arm == "shuffle":
        return offset
    if arm == "block":
        return np.full_like(offset, 7)
    if arm == "priority":
        return np.where(minority, 0, 7)
    if arm == "perfect":
        return np.zeros_like(offset)
    if arm in ("fold", "adaptive"):
        # Integer draw on a common denominator divisible by 25 and 3600g.
        top = 1152*g + (2*count-900 if arm == "adaptive" else 0)
        return np.where(mode < top, 7, early)
    return early


def choose(passed, order):
    index = np.take_along_axis(passed, order, axis=1).argmax(-1)
    head = order[np.arange(len(order)), index]
    # All-reject contexts contribute only KL. Give them the same fixed context.
    return np.where(passed.any(-1), head, 0)


def judge(valid, arm, g, count, tags, positions, mode, grades):
    if valid.ndim != 2 or valid.shape[1] != 8:
        raise ValueError("expected slates of eight")
    if arm == "perfect":
        return valid, valid.argmax(-1), {}
    n = len(valid)
    minority = tags.integers(2, size=n, dtype=np.uint8)
    word = minority[:, None] ^ (np.arange(8) != 0)
    offset = positions.integers(8, size=n, dtype=np.uint8)
    u = mode.integers(3600*g, size=n) if arm in ("fold", "adaptive") else None
    order = place(slots(arm, minority, offset, g, count, u))
    coins = grades.integers(8, size=valid.shape, dtype=np.uint8)
    passed = np.where(valid, word == 1, coins < 2+3*word)
    trace = dict(settings=word, position_draw=offset, order=order, coin=coins)
    if u is not None:
        trace["route_draw"] = u
    return passed, choose(passed, order), trace
