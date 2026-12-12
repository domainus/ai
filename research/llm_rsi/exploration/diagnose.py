"""Which new state transitions appeared in public Cycle 3 training? No exam access."""

import json

import numpy as np

from ..admission.design import K, SEEDS
from ..admission.prepare import TRAINING, check_training
from ..admission.public import TABLE


def missing(batch, opcode):
    row, t = np.where(batch["ops"] == opcode)
    if len(np.unique(row)) != len(row):
        raise ValueError("expected one exposure per selected prompt")
    actions = batch["tokens"][row]
    index = np.arange(len(row))
    x = actions[index, :, t-1] % 8
    x[t == 0] = 0
    good = actions[index, :, t] % 8 == TABLE[opcode, x]
    valid = batch["valid"][row]
    if (valid & ~good).any():
        raise ValueError("a correct path must have a correct local transition")
    picked = np.zeros_like(valid)
    picked[index, batch["selected"][row]] = True
    passed = batch["scores"][row] > 0
    masks = (np.ones_like(good), good, valid, picked & good, picked & valid, picked & valid & passed)
    return np.array([(np.bincount(x[mask], minlength=8) == 0).sum() for mask in masks])


def diagnose():
    check_training()
    result = {}
    for arm in ("perfect", "robust25", "frozen_robust25"):
        totals = np.zeros(6, dtype=int)
        for s in SEEDS:
            for g in range(1, K+1):
                with np.load(TRAINING / str(s) / arm / f"examples_{g}.npz", allow_pickle=False) as batch:
                    totals += missing(batch, g+2)
        result[arm] = dict(zip(("queried", "correct", "valid", "chosen_correct", "chosen_valid",
                               "admitted_valid"), totals.tolist(), strict=True))
    return {"cells": len(SEEDS)*K*8, "missing": result}


if __name__ == "__main__":
    print(json.dumps(diagnose(), sort_keys=True, indent=2))
