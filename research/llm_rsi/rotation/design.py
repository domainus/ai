"""Registered schedules. Each arm observes the same sequence of public prompts."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, K, SEARCH, SFT, WARM

SEEDS = tuple(range(601, 617))
CANDIDATE, FAMILY = "rotate", 90
PROJECTED = (CANDIDATE, "fixed", "never", "paired", "flat", "frozen", "perfect")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown deployment policy")


def exploration(arm, ops, g):
    if arm not in PROJECTED+("gradient",):
        raise ValueError("unknown exploration policy")
    if arm == "never":
        return np.zeros(len(ops))
    return .5*(ops[:, 0] == g+2)
