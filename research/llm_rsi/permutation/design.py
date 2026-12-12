"""Registered training, ordinary deployment, and comparison arms."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, SEARCH, WARM

K, SEEDS = 6, tuple(range(1601, 1617))
CANDIDATE, FAMILY = "shield", 145
BALANCED = (CANDIDATE, "confirm", "low", "blank", "static", "separate", "pass", "cover")
FORECAST = (*BALANCED, "joint", "repeat", "iid_gate", "local_gate", "reveal_gate")
PROJECTED = (*FORECAST, "raw", "frozen", "perfect")
SFT = ("anchor_sft", "full_sft", "matching_sft")
CALIBRATED = (*PROJECTED, "matching_sft")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))
BATCH = np.array([0, 26, 26, 26, 26, 26, 25, 25])


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown deployment")


def route(arm, g):
    if arm in ("gradient", "frozen") and g > 1:
        return "native"
    if arm == "reveal_gate":
        return "reveal"
    if arm in ("iid_gate", "local_gate"):
        return "iid"
    if arm == "repeat":
        return "same"
    if arm in PROJECTED or arm == "gradient":
        return "spread"
    raise ValueError("unknown acquisition")
