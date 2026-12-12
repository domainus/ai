"""One presentation intervention, independent grader draws and explicit credit rules."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, SEARCH, SFT, WARM

K, SEEDS = 6, tuple(range(1101, 1117))
CANDIDATE, FAMILY = "signed", 110
PROJECTED = (CANDIDATE, "unshifted", "threshold", "adaptive", "neutral", "positive",
             "winner", "uniform", "frozen", "perfect")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))
BATCH = 22 + np.arange(40) % 2


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown policy")


def probability(arm):
    if arm not in (*PROJECTED, "gradient"):
        raise ValueError("unknown grader")
    return {"threshold": 3, "unshifted": 0, "adaptive": 0, "perfect": 0}.get(arm, 7)


def preference(arm, ids, history):
    if arm in ("threshold", "unshifted"):
        return (ids//8+ids % 8+1) % 8
    return history.argmax(-1)[ids-24]


def judge(arm, valid, state, favorite, activate, shifts, grades):
    """The simulator sees public validity. Only the returned bit is passed to the learner."""
    if arm == "perfect":
        return valid.copy(), {}
    draw = activate.integers(7, size=state.shape, dtype=np.uint8)
    shift = shifts.integers(8, size=state.shape, dtype=np.uint8)
    coin = grades.integers(32, size=state.shape, dtype=np.uint8)
    display = (state+np.where(draw < probability(arm), shift, 0)) % 8
    false_rate = np.where(display == favorite[:, None], 25, 1)
    points = np.where(valid, 16 if arm == "neutral" else 28, false_rate)
    return coin < points, dict(activation=draw, shift=shift, coin=coin, displayed=display,
                               favorite=favorite, grade_points=points)


def evidence(arm, row, state, passed):
    """Use every queried grade for signed credit. Labels never enter this function."""
    credit = passed.astype(np.int64)
    if arm == "winner":
        credit *= 8*(np.arange(8) == passed.argmax(-1)[:, None])
    elif arm != "positive":
        credit = 2*credit-1
    change = np.zeros((40, 8), np.int64)
    np.add.at(change, (row[:, None], state), credit)
    return change
