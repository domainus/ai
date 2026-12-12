"""Grade routes preserve the confusion matrix at every candidate position."""

import numpy as np

from ..exploration.design import INITIAL_COUNT, SEARCH, SFT, WARM

K, SEEDS = 6, tuple(range(901, 917))
CANDIDATE, FAMILY = "alternate", 100
FORECAST_ARMS = (CANDIDATE, "shared", "fresh", "critical", "mixed")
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


def fraction(arm, g, count):
    """Share fraction. Fresh has no shared slates and uses independent settings."""
    if not 1 <= g <= K or not 0 <= count <= 900 or arm not in (*PROJECTED, "gradient"):
        raise ValueError("unregistered route")
    if arm == "adaptive":
        return 1800*g+2*count-900, 3600*g
    return {"critical": (1, 2), "mixed": (2, 3), "shared": (1, 1)}.get(arm, (0, 1))


def judge(valid, arm, g, count, tags, mode, grades):
    """Generate all decisions before selection. No grade depends on a sibling answer."""
    if arm == "perfect":
        return valid, {}
    top, bottom = fraction(arm, g, count)
    starts = tags.integers(2, size=valid.shape, dtype=np.uint8)
    choice = mode.integers(bottom, size=(len(valid), 1))
    flip = (choice >= top) & (np.arange(valid.shape[1]) % 2 == 1)
    word = starts if arm == "fresh" else starts[:, :1] ^ flip
    coins = grades.integers(8, size=valid.shape, dtype=np.uint8)
    passed = np.where(valid, word == 1, coins < 1+4*word)
    return passed, dict(settings=word, tag_draws=starts, route_draw=choice, coin=coins)
