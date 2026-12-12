"""Frozen public design. A teaching group and a shared verifier query can differ."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, SEARCH, WARM

K, SEEDS = 6, tuple(range(1701, 1717))
CANDIDATE, FAMILY = "switch", 145
FORECAST = (CANDIDATE, "pair", "triple", "broad", "wide", "adaptive", "rotor",
            "static", "separate", "accept", "fast")
PROJECTED = (*FORECAST, "solo", "nominal", "raw", "frozen", "perfect")
SFT = ("anchor_sft", "full_sft", "matching_sft")
CALIBRATED = (*PROJECTED, "matching_sft")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))
BATCH = np.array([0, 27, 27, 27, 27, 24, 24, 24])
SLOTS, UNIT = BATCH*8, 1 << 28
LABEL = np.arange(8, dtype=np.uint8)
BIT = (1 << LABEL).astype(np.uint8)
POP = np.array([i.bit_count() for i in range(256)], np.uint8)


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown deployment")


def route(arm, g):
    if type(g) is not int or not 1 <= g <= K or arm not in (*PROJECTED, "gradient"):
        raise ValueError("unknown visit or arm")
    if arm in ("frozen", "gradient") and g > 1:
        return "native"
    if arm in ("solo", "nominal"):
        return "singleton"
    if arm in ("static", "rotor", "pair"):
        return "pair"
    if arm in ("broad", "wide", "adaptive", "triple"):
        return arm
    return "broad" if g <= 2 else "pair"
