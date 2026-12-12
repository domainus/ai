"""Protocol shared by training and analysis. No held-out data or feedback."""

from .law import FIXED, PERFECT, adaptive

SEEDS = tuple(range(1, 17))
PILOTS = (901, 902, 903)
LENGTHS = (3, 4, 4, 5, 5)
RECURSIVE = ("rank", "cap", "drift_rank", "drift_cap", "perfect")
TRAINED = (*RECURSIVE, "frozen_cap", "frozen_drift_cap", "sft")
SEARCH = ("search_rank", "search_cap", "search_perfect")
CANDIDATES = ("cap", "drift_cap")
WIDTHS = (1, 2, 3, 4, 5, 6, 8, 16, 32, 64)
BUDGETS = (1, 4, 16, 64)
DECISIONS = 128


def channel_for(arm, previous):
    if arm in ("perfect", "search_perfect"):
        return PERFECT
    return adaptive(previous) if "drift" in arm else FIXED
