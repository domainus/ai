"""Extra post-retirement refit of the tenth trial. No inference or examination."""

from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context

import numpy as np

from ..conflict import design
from ..conflict.model import restore
from ..ordering.audit import refit
from ..policy import deterministic
from ..prepare import CORES, require
from ..records import HERE, load, sha, validate

ROOT = HERE/"conflict"
TRAIN = ROOT/"artifacts"/"c10"/"training"


@deterministic
def verify(seed):
    base = TRAIN/str(seed)
    initial = restore(base/"initial.npz")
    with np.load(base/"warm.npz", allow_pickle=False) as f:
        refit(dict(f), load(base/"warm.json"), None, initial, seed=seed)
        steps = len(f["losses"])
    for arm in design.ARMS:
        before = initial
        for g in range(1, design.K+1):
            stats = load(base/arm/f"train_{g}.json")
            after = restore(base/arm/f"model_{g}.npz")
            with np.load(base/arm/f"examples_{g}.npz", allow_pickle=False) as f:
                refit(dict(f), stats, before, after, projected_arms=design.PROJECTED)
                steps += len(f["losses"])
            before = after
    return steps


def check():
    path = ROOT/"results"/"training.json"
    receipt = load(ROOT/"results"/"receipt.json")
    require(receipt["evaluation"] == receipt["recheck"] and
            sha(path) == load(ROOT/"results"/"freeze.json")["training"], "retired training required")
    validate(TRAIN, load(path)["files"])
    with ProcessPoolExecutor(CORES, mp_context=get_context("spawn")) as pool:
        counts = list(pool.map(verify, design.SEEDS))
    return {"training_sha256": sha(path), "checkpoints": len(counts)*(1+design.K*len(design.ARMS)),
            "steps_by_seed": counts, "optimizer_steps": sum(counts), "all_weights_and_losses_equal": True}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
