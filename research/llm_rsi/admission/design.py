"""Public settings only. No holdout construction, scoring or access paths."""

SEEDS = tuple(range(201, 217))
K, WARM = 5, 128
CANDIDATE = "robust25"
PRIMARY = ("rank", "cap", "shared5", "robust25")
FROZEN = ("frozen_shared5", "frozen_robust25")
SFT = ("anchor_sft", "full_sft")
ARMS = (*PRIMARY, "iid5", *FROZEN, "perfect", *SFT)
SEARCH = tuple(f"search_{name}" for name in (*PRIMARY, "perfect"))
CONTROLS = ("rank", "cap", "shared5", "frozen_robust25", *SFT, *SEARCH[:-1])
INITIAL_COUNT = 450
