from itertools import product
from math import comb

import numpy as np

from research.llm_rsi.phase3 import root_value as r


def test_single_action_ceiling_matches_joint_enumeration():
    rng = np.random.default_rng(145)
    records = []
    for n in (2, 3, 4):
        a = rng.integers(0, 17, size=(r.COPIES, len(r.SIZES), n))
        records.append(dict(hits=a, picks={"zero": 0}, extra=a[:, :, 0]))
    computed = r.report(records)
    for k in (1, 4, 16):
        row = computed[str(k)]
        def points(hits):
            return sum(comb(16, k)-comb(16-h, k) for h in hits.ravel())
        exact = max(sum(points(z["hits"][:, :, p]) for z, p in zip(records, policy))
                    for policy in product(range(2), range(3), range(4)))
        assert row["points"][str(r.COPIES)] == exact
        assert row["controls"]["zero"] == row["controls"]["extra"]
        for a, b in ((1, 2), (2, 4), (4, 12), (3, 6), (6, 12)):
            assert row["points"][str(a)] >= row["points"][str(b)]
        assert exact <= sum(row["rung_bound"])
