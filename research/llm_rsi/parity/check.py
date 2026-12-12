"""Recheck the fixed program statistics and all candidate stress choices."""

import numpy as np

from ..cadence.check import check_paths, pressure
from ..conflict.check import calibration
from ..ordering.check import path_mass, sampling_inputs, search_sampling
from ..prepare import require
from ..temporal import envelope, retention, votes
from .design import INITIAL_COUNT, ARMS, CANDIDATE, K, SEARCH, SEEDS


def check(folder, bank):
    panels = ambiguous = 0
    for s in SEEDS:
        root = folder/str(s)
        with np.load(root/"initial.npz", allow_pickle=False) as f:
            base, size = votes.initial(f, s, "c14", INITIAL_COUNT)
            panels += size
            ambiguous += envelope.verify(f)
            upper, p = f["upper"], path_mass(f)
            require(((upper >= p-1e-10) & (upper <= 1)).all(), "initial envelope")
            row = bank[s, "initial", 0]
            retention.verify(row, f)
            check_paths(row, p, upper, f["certified"])
            pressure(row, f, p)
            calibration(row, f, p)
            sampling_inputs(row, p)
            search_sampling(bank, s, p, SEARCH, K)
        for arm in ARMS:
            for g in range(1, K+1):
                row = bank[s, arm, g]
                with np.load(root/f"{arm}_{g}.npz", allow_pickle=False) as f:
                    ambiguous += envelope.verify(f)
                    if arm != "perfect":
                        count = row["training"].get("selected_valid", INITIAL_COUNT)
                        panels += votes.bind(f, base, count)
                    p = path_mass(f)
                    sampling_inputs(row, p)
                    check_paths(row, p, upper, f["certified"])
                    if arm == CANDIDATE:
                        retention.verify(row, f)
                        pressure(row, f, p)
    expected = len(SEEDS)*63*128*(1+K*len(ARMS))
    require(panels == expected, "deployment panel count")
    return {"panels": panels, "votes": 195*panels, "ambiguous_alias_pairs": ambiguous}
