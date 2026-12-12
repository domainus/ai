"""Recheck the fixed program statistics and all candidate stress choices."""

import numpy as np

from ..cadence.check import check_paths, pressure
from ..admission.evaluate import WIDTHS
from ..dependence.panels import channel
from ..law import winner
from ..metrics import grade_counts
from ..prepare import require
from .design import ARMS, CANDIDATE, K, SEEDS


def calibration(row, archive, p):
    truth = archive["valid"][:, :, 0]
    for rule in ("copy25", "fallback"):
        grades = archive["grades_"+rule][:, :, 0]
        for n in WIDTHS:
            count = (128//n)*n
            slates = grades[:, :count].reshape(63, -1, n)
            mask = truth[:, :count].reshape(slates.shape)
            idx = np.argmax(slates, axis=2)
            require(np.array_equal(idx, archive[f"index_{rule}_{n}"]), "calibration selection")
            pos = (*np.indices(idx.shape), idx)
            got = grade_counts(mask[pos], slates[pos])
            saved = row["stress"][rule][str(n)]
            require(saved["groups"] == idx.size and all(saved[k] == got[k] for k in ("tp", "fp", "tn", "fn")),
                    "calibration confusion")
            target, expected = winner(p, n, channel(rule).floating())
            require(abs(float(target.mean())-saved["predicted_accuracy"]) < 1e-14 and
                    abs(float(expected.mean())-saved["predicted_acceptance"]) < 1e-14,
                    "calibration forecast")


def check(folder, bank):
    for s in SEEDS:
        root = folder/str(s)
        with np.load(root/"initial.npz", allow_pickle=False) as f:
            upper, p = f["upper"], f["p"]
            require(((upper >= p-1e-10) & (upper <= 1)).all(), "initial envelope")
            row = bank[s, "initial", 0]
            check_paths(row, p, upper, f["certified"])
            pressure(row, f, p)
            calibration(row, f, p)
        for arm in ARMS:
            for g in range(1, K+1):
                row = bank[s, arm, g]
                with np.load(root/f"{arm}_{g}.npz", allow_pickle=False) as f:
                    p = f["p"]
                    check_paths(row, p, upper, f["certified"])
                    if arm == CANDIDATE:
                        pressure(row, f, p)
