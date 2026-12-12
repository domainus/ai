"""Check every public first-decision array against its original signed training receipt."""

from pathlib import Path

import numpy as np

from ..prepare import require
from ..records import HERE, load, sha, write


def inspect(tape, projected):
    expected = {"ticket": ((900, 8), np.uint64), "first_mass": ((900, 8, 8), np.float64),
                "first_w": ((900, 8, 8), np.float64), "first_logits": ((900, 8, 16), np.float32),
                "refinements": ((len(tape["refinements"]), 2), np.uint64)}
    if projected:
        expected.update({k: ((40, 8), np.float64) for k in ("target", "body_prior", "surface")})
    for key, (shape, dtype) in expected.items():
        x = tape[key]
        require(x.shape == shape and x.dtype == dtype and np.isfinite(x).all(), f"incomplete {key}")
    return len(expected)


def check(name, number):
    folder = HERE/name
    training = folder/"results"/"training.json"
    require(load(folder/"results"/"freeze.json")["training"] == sha(training), "unbound training")
    training_data = load(training)
    config = training_data["config"]
    proposals = arrays = files = 0
    for seed in config["seeds"]:
        for arm in config["arms"]:
            if arm in ("anchor_sft", "full_sft"):
                continue
            for g in range(1, config["generations"]+1):
                key = f"{seed}/{arm}/examples_{g}.npz"
                path = folder/"artifacts"/f"c{number}"/"training"/key
                require(sha(path) == training_data["files"][key], "training archive mismatch")
                with np.load(path, allow_pickle=False) as f:
                    arrays += inspect(f, arm != "gradient")
                    proposals += f["ticket"].size
                    files += 1
    return {"training": sha(training), "arrays": arrays, "proposals": proposals, "files": files}


if __name__ == "__main__":
    studies = {"signed": 12, "temporal": 13, "parity": 14}
    result = {key: check(key, n) for key, n in studies.items()}
    result["source"] = sha(Path(__file__))
    path = Path(__file__).with_name("tapes12to14.json")
    if path.exists():
        require(result == load(path), "changed public arrays")
    else:
        write(path, result)
    print(result)
