"""Registered short-intervention schedules."""

SEEDS = tuple(range(101, 117))
WARM_STEPS = 32
K = 10
PREFIXES = (0, 2, 3, 5, 10)
ARMS = tuple(f"{base}{n}" for base in ("drift", "frozen_drift") for n in PREFIXES) + ("sft", "perfect")
CANDIDATES = ("drift2", "drift3", "drift5", "drift10")


def mode(arm, step):
    if arm not in ARMS or not 1 <= step <= K:
        raise ValueError("unknown arm or intervention round")
    if arm in ("sft", "perfect"):
        return arm
    prefix, count = arm.split("drift")
    rule = "cap" if step <= int(count) else "rank"
    return prefix + "drift_" + rule


def next_rule(arm, g):
    return "cap" if mode(arm, min(g + 1, K)).endswith("cap") else "rank"
