"""Recheck the fixed program statistics and all candidate stress choices."""

import numpy as np

from ..cadence.check import check_paths, pressure
from ..conflict.check import calibration
from ..ordering.check import path_mass, sampling_inputs, search_sampling
from ..prepare import require
from .design import ARMS, CANDIDATE, K, SEARCH, SEEDS


def check(folder, bank):
    for s in SEEDS:
        root = folder/str(s)
        with np.load(root/"initial.npz", allow_pickle=False) as f:
            upper, p = f["upper"], path_mass(f)
            require(((upper >= p-1e-10) & (upper <= 1)).all(), "initial envelope")
            row = bank[s, "initial", 0]
            check_paths(row, p, upper, f["certified"])
            pressure(row, f, p)
            calibration(row, f, p)
            sampling_inputs(row, p)
            search_sampling(bank, s, p, SEARCH, K)
        for arm in ARMS:
            for g in range(1, K+1):
                row = bank[s, arm, g]
                with np.load(root/f"{arm}_{g}.npz", allow_pickle=False) as f:
                    p = path_mass(f)
                    sampling_inputs(row, p)
                    check_paths(row, p, upper, f["certified"])
                    if arm == CANDIDATE:
                        pressure(row, f, p)
