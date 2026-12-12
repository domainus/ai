"""Fixed comparisons and budgets for the first GPU experiment. No model or exam I/O."""

from itertools import product
from math import comb

RUNS = tuple(range(3101, 3117))
STEPS = 4096
POLICY_PEAK = .00015
JUDGE_PEAK = .0002
CELLS = (5, 6, 7, 8)
PER_CELL = 24
LARGE = 2
SEARCH = (1, 2, 4, 8, 16, 32, 64)
K = (1, 4, 16, 64)
STUDY = ("early", "late", "recent", "native", "rank", "frozen", "perfect", "sft", "matched")
DEPLOYMENTS = ("rank_search", "guard_search")
PASS = tuple(f"pass{k}" for k in K)
GROWTH = (*PASS, "coverage")
CONTROLS = ("recent", "native", "rank", "frozen", "sft", "matched")
PRIMARY = ("sft", "matched", "frozen", *DEPLOYMENTS)
HISTORY = tuple(range(1, 6))
PRESSURE = ("correlation", "shared", "within", "score", "decline",
            "loose", "strict", "safer", "yield", "lift", "rotate")


def comparisons():
    """(name, greater, smaller, metric). Effects for A already subtract their margins."""
    for key in PRESSURE:
        yield f"A/{key}", "pressure", "zero", key
    for metric in PASS:
        yield f"B/{metric}", "early/5", "late/5", metric
    for g, metric in product(HISTORY, GROWTH):
        prev = "initial" if g == 1 else f"early/{g-1}"
        yield f"C/step{g}/{metric}", f"early/{g}", prev, metric
    yield "C/greedy", "early/5", "initial", "greedy"
    for other, metric in product(CONTROLS, GROWTH):
        yield f"C/{other}/{metric}", "early/5", f"{other}/5", metric
    for other, metric in product(DEPLOYMENTS, PASS):
        yield f"C/{other}/{metric}", "early/5", f"{other}/5", metric


def sign_bound(wins):
    """Independent paired seeds. Ties never count as wins."""
    n = len(RUNS)
    if type(wins) is not int or not 0 <= wins <= n:
        raise ValueError("sign count")
    return sum(comb(n, i) for i in range(wins, n+1))/2**n
