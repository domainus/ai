"""Public Cycle 5 schedule. The deployment verifier always checks complete paths."""

SEEDS = tuple(range(401, 417))
K, WARM, INITIAL_COUNT, FAMILY = 5, 128, 450, 90
CANDIDATE = "local50"
SFT = ("anchor_sft", "full_sft")
LOCAL = ("local50", "local0", "uniform", "frozen_local50", "perfect")
WHOLE = ("whole0", "whole50")
ARMS = (*LOCAL, *WHOLE, "first50", *SFT)
SEARCH = tuple("search_"+rule for rule in ("rank", "cap", "short5", "copy25", "fallback", "perfect"))
CONTROLS = tuple(a for a in ARMS+SEARCH if a != CANDIDATE and not a.endswith("perfect"))


def exploration(arm):
    if arm not in ARMS or arm in SFT:
        raise ValueError("expected a challenge learner")
    if arm == "uniform":
        return 1.
    return 0. if arm in ("local0", "whole0") else .5


def deploy(arm):
    if arm in ARMS:
        return "perfect" if arm == "perfect" else "fallback"
    if arm in SEARCH:
        return arm.removeprefix("search_")
    raise ValueError("unknown policy")
