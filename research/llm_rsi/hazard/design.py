"""Registered schedules. Each arm observes the same sequence of public prompts."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, K, SEARCH, SFT, WARM

SEEDS = tuple(range(501, 517))
CANDIDATE, FAMILY = "pulse", 90
PROJECTED = (CANDIDATE, "always", "never", "raw", "flat", "frozen", "perfect")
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
    if arm == "always":
        return np.full(len(ops), .5)
    return .5*(ops[:, 0] == g+2)


def prior_weight(arm, ids, g):
    # ids are input tokens (opcode * 8 + incoming residue).
    visits = g+3-ids.astype(int)//8
    if not (visits >= 1).all():
        raise ValueError("cannot fit an unseen row")
    return np.full(len(ids), .1) if arm == "flat" else visits/10
