"""Rebuild the analytic forecast inputs and pressure limits from immutable arrays."""

import numpy as np

from ..dependence.panels import channel
from ..evaluate import bounded_gap
from ..law import winner
from ..metrics import discoveries, grade_counts
from ..prepare import require
from .design import ARMS, CANDIDATE, K, SEEDS


def check_paths(row, p, initial_upper, flags):
    require(p.shape == initial_upper.shape == flags.shape == (63,), "path shape")
    prob = discoveries(p)
    certified = (discoveries(initial_upper) < .5-1e-6) & (prob >= .5+1e-6)
    require(np.array_equal(certified, flags), "certified flags")
    for j, name in enumerate(("6", "8", "10", "all")):
        group = slice(None) if j == 3 else slice(21*j, 21*j+21)
        r = row["rungs"][name]
        require(abs(float(prob[group].mean())-r["exact@64"]) < 1e-14 and
                abs(float(p[group].mean())-r["exact@1"]) < 1e-14, "analytic forecast mass")
        require(r["certified"] == float(certified[group].mean()), "certified count")


def pressure(row, data, p):
    """Candidate at g=0 or later, including observed and expected pressure."""
    if row["g"]:
        grades, valid, stats = data["scores"], data["valid"], row["stress"]
        prefix = "index_"
    else:
        grades = data["grades_fallback"][:, :, 0]
        valid, stats = data["valid"][:, :, 0], row["stress"]["fallback"]
        prefix = "index_fallback_"
    judge = channel("fallback")
    for n in (8, 64):
        cell = stats[str(n)]
        groups = grades.reshape(63, -1, n)
        mask = valid.reshape(groups.shape)
        idx = groups.argmax(-1)
        require(np.array_equal(idx, data[prefix+str(n)]), "pressure choice")
        loc = (*np.indices(idx.shape), idx)
        measured = grade_counts(mask[loc], groups[loc])
        require(all(measured[k] == cell[k] for k in ("tp", "fp", "fn", "tn")), "pressure counts")
        q, a = winner(p, n, judge.floating())
        gap = float((a-q).mean())
        require(abs(float(q.mean())-cell["predicted_accuracy"]) < 1e-14 and
                abs(float(a.mean())-cell["predicted_acceptance"]) < 1e-14 and
                abs(gap-cell["predicted_gap"]) < 1e-14 and
                cell["bounded"] == bounded_gap(p, n, judge, gap), "pressure forecast")


def check(folder, bank):
    for s in SEEDS:
        root = folder/str(s)
        with np.load(root/"initial.npz", allow_pickle=False) as f:
            upper, p = f["upper"], f["p"]
            require(((upper >= p-1e-10) & (upper <= 1)).all(), "initial envelope")
            row = bank[s, "initial", 0]
            check_paths(row, p, upper, f["certified"])
            pressure(row, f, p)
        for arm in ARMS:
            for g in range(1, K+1):
                row = bank[s, arm, g]
                with np.load(root/f"{arm}_{g}.npz", allow_pickle=False) as f:
                    p = f["p"]
                    check_paths(row, p, upper, f["certified"])
                    if arm == CANDIDATE:
                        pressure(row, f, p)
