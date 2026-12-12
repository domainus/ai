"""The only difference between the paired learners is the rejected-target coefficient."""

SEEDS = tuple(range(301, 317))
K, WARM = 5, 128
CANDIDATE = "abstain"
FROZEN = ("frozen_abstain", "frozen_fallback")
SFT = ("anchor_sft", "full_sft")
PREFIX = ("rank", "cap", "short5", "copy25")
ARMS = ("abstain", "fallback", *FROZEN, *PREFIX, "perfect", *SFT)
SEARCH = tuple(f"search_{rule}" for rule in (*PREFIX, "fallback", "perfect"))
CONTROLS = ("fallback", "frozen_abstain", *PREFIX, *SFT, *SEARCH[:-1])
INITIAL_COUNT = 450
