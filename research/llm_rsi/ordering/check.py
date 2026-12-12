"""Recheck the fixed program statistics and all candidate stress choices."""

import numpy as np

from ..cadence.check import check_paths, pressure
from ..conflict.check import calibration
from ..dependence.panels import channel
from ..law import winner
from ..metrics import discoveries
from ..prepare import require
from .design import ARMS, CANDIDATE, K, SEARCH, SEEDS


def path_mass(data):
    """Bind the scored law to the conditional probabilities of both valid aliases."""
    lengths = np.repeat([6, 8, 10], 21)
    aliases = data["aliases"]
    require(aliases.shape == (63, 10, 2) and np.isfinite(aliases).all() and (aliases >= 0).all(),
            "alias probabilities")
    weight = aliases.sum(-1)
    require((weight <= 1+1e-14).all(), "alias mass")
    p = np.where(np.arange(10) < lengths[:, None], weight, 1.).prod(axis=1)
    require(np.array_equal(p, data["p"]), "path product")
    return p


def sampling_inputs(row, p):
    # recount() has already linked the integer numerators to raw winners.
    for j, name in enumerate(("6", "8", "10", "all")):
        group = p if name == "all" else p[21*j:21*j+21]
        item = row["rungs"][name]
        require(item["items"] == len(group) and item["tp"]+item["fn"] == item["numerators"]["pass@1"],
                "sampling observations")
        require(abs(item["exact@1"]-float(group.mean())) < 1e-14 and
                abs(item["exact@64"]-float(discoveries(group).mean())) < 1e-14, "sampling probabilities")


def search_sampling(bank, seed, p, arms, k):
    for arm in arms:
        rule = arm.removeprefix("search_")
        for g in range(1, k+1):
            if rule == "perfect":
                q = discoveries(p, g+1)
            else:
                q, _ = winner(p, g+1, channel(rule).floating())
            sampling_inputs(bank[seed, arm, g], q)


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
