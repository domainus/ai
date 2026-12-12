"""Two-visit proposal budgets match per input. Pressure varies by schedule."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, SEARCH, SFT, WARM
from ..policy import rng

K, SEEDS = 6, tuple(range(801, 817))
CANDIDATE, FAMILY = "weight", 95
FORECAST_ARMS = (CANDIDATE, "equal", "invert", "spread")
PROJECTED = (*FORECAST_ARMS, "adaptive", "frozen", "perfect")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown policy")


def groups(seed):
    stream = rng("c9-order", seed)
    result = np.empty((5, 8), np.uint8)
    for row in result:
        row[stream.permutation(8)] = [0, 0, 1, 1, 2, 2, 2, 2]
    return result.reshape(-1)


def allocation(seed, arm, g):
    """Batch size and exact numerator and denominator of c, sorted by input ID."""
    if arm not in (*PROJECTED, "gradient") or not 1 <= g <= K:
        raise ValueError("invalid allocation")
    order = groups(seed)
    b = 4+2*((g+1)//2)**2
    small = order == (g-1) % 2
    count = np.where(order == 2, 45-b, b if arm == "spread" else np.where(small, 1, 2*b-1))
    variable = (order != 2) & (arm not in ("equal", "spread"))
    c = np.where(small ^ (arm == "invert"), 1, 6)
    return count, np.where(variable, c, 7), np.where(variable, 1, 2)


def rates(arm, g, passed):
    if arm == "perfect":
        return 1., 0.
    delta = (2*passed/900-1)/(32*g) if arm == "adaptive" else 0.
    return .25+delta, .2
