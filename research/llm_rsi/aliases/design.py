"""Coupled trajectories, independent semantic and presentation randomness."""

from ..exploration.design import INITIAL_COUNT, K, SEARCH, SFT, WARM

SEEDS = tuple(range(701, 717))
CANDIDATE, FAMILY = "keep", 90
MATCHED = (CANDIDATE, "half", "raw")
PROJECTED = (*MATCHED, "never", "flat", "frozen", "perfect")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))
LAMBDA = {a: (1. if a == "raw" else .5 if a == "half" else 0.) for a in PROJECTED}


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown policy")


def exposure(arm, g):
    if arm not in PROJECTED+("gradient",) or not 1 <= g <= K:
        raise ValueError("training scope")
    return .5 if g == 1 and arm != "never" else 0.


def beta(arm, g):
    return .1 if arm == "flat" else g/10
