"""Study constants and public first-residue protocol."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, SEARCH, SFT, WARM
from ..signed.design import BATCH
from ..temporal.design import additive
from .evidence import prior

K, SEEDS = 6, tuple(range(1501, 1517))
CANDIDATE, FAMILY = "spread", 125
FORECAST = (CANDIDATE, "reveal", "iid", "same", "accept", "accept_reveal",
            "complete", "iid_complete", "stranded", "fast", "static")
PROJECTED = (*FORECAST, "frozen", "perfect")
ARMS = (*PROJECTED, "gradient", *SFT)
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown policy")


def initial():
    return prior(additive(np.arange(24, 64)))


def route(arm):
    if arm in ("reveal", "complete", "accept_reveal"):
        return "reveal"
    if arm in ("iid", "iid_complete"):
        return "iid"
    if arm == "same":
        return "same"
    if arm in ARMS and arm not in SFT:
        return "spread"
    raise ValueError("unknown route")
