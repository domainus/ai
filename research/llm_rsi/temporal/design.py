"""Six visits with a fixed presentation budget. The first residue has an explicit prior."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, SEARCH, SFT, WARM
from ..signed.design import BATCH
from .law import EARLY, ORDERS

K, SEEDS = 6, tuple(range(1201, 1217))
CANDIDATE, FAMILY = "early", 110
PROJECTED = (CANDIDATE, "late", "steady", "unshifted", "full", "shared",
             "moving", "static", "frozen", "perfect")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))
PRIOR = 90


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown policy")


def probability(arm, g):
    if arm not in (*PROJECTED, "gradient") or not 1 <= g <= K:
        raise ValueError("unknown grader or visit")
    return 0 if arm == "perfect" else ORDERS.get(arm, EARLY)[g-1]


def additive(ids):
    return (ids//8+ids % 8+1) % 8


def prior():
    scores = np.zeros((40, 8), np.int64)
    scores[np.arange(40), additive(np.arange(24, 64))] = PRIOR
    return scores


def preference(arm, ids, history):
    return history.argmax(-1)[ids-24] if arm == "moving" else additive(ids)


def judge(arm, g, ids, valid, state, favorite, activate, shifts, grades):
    """Choose the display after the proposal. Only the grade bit enters credit."""
    if arm == "perfect":
        return valid.copy(), {}
    shared = arm == "shared"
    shape = (40, 1) if shared else state.shape
    draw = activate.integers(7, size=shape, dtype=np.uint8)
    shift = shifts.integers(8, size=shape, dtype=np.uint8)
    coin = grades.integers(32, size=state.shape, dtype=np.uint8)
    change = np.where(draw < probability(arm, g), shift, 0)
    display = (state+(change[ids-24] if shared else change)) % 8
    points = np.where(valid, 28, np.where(display == favorite[:, None], 25, 1))
    return coin < points, dict(activation=draw, shift=shift, coin=coin, displayed=display,
                               favorite=favorite, grade_points=points)


def evidence(row, state, passed):
    change = np.zeros((40, 8), np.int64)
    np.add.at(change, (row[:, None], state), 2*passed.astype(np.int64)-1)
    return change
