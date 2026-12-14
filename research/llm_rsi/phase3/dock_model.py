"""Qwen3-4B reads a failed scheduler's retrospective. Cache frozen activations only."""

from hashlib import file_digest, sha256
from itertools import product
import json

import numpy as np

from . import factor_model as fm
from .domain import HERE
from .proposer import MODEL

CACHE = HERE/"artifacts"/"dock-credit"
SHAPES = (4, 2, 3, 3, 2, 2, 2)
CONTEXT = tuple(product(*map(range, SHAPES)))
PROMPT = """A warehouse robot must push each load along a prescribed track. It can walk around loads but cannot walk through them. Moving a load can block the support cell behind another load. The attempt stopped with no permitted next move before all deliveries. Decide whether to discourage a specific earlier push during training.
Delay to first alarm (0 immediate, 1 next two moves, 2 within six, 3 later): {}
The same load moved again before the alarm: {}
Walking area right after the push (0 smaller, 1 same, 2 bigger): {}
Other active routes directly blocked (0 fewer, 1 same, 2 more): {}
Load was delivered on this push: {}
The new position obstructed a pending move at the alarm: {}
The push put the robot in a different part of the floor with some new cells accessible: {}
All flags use 1 for yes and 0 for no. Should we penalize the choice? Respond Yes or No."""


def save():
    if CACHE.exists():
        raise FileExistsError(CACHE)
    with (MODEL/"model.safetensors").open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    if digest != json.loads((HERE/"inventory.json").read_bytes())["model"]["weights_sha256"]:
        raise ValueError("unexpected weights")
    data, meta = fm.extract(CONTEXT, template=PROMPT)
    meta.update(weights=digest, sources={x: sha256((HERE/x).read_bytes()).hexdigest() for x in
                                        ("dock_model.py", "factor_model.py", "factor_lora.py")})
    meta["activations"] = {k: sha256(v.tobytes()).hexdigest() for k,v in data.items()}
    CACHE.mkdir()
    with (CACHE/"last.npz").open("xb") as f:
        np.savez(f, **data)
    with (CACHE/"receipt.json").open("x") as f:
        print(json.dumps(meta, sort_keys=True), file=f)
    print(meta["model"], meta["tokens"], meta["direct_max"], meta["seconds"])


if __name__ == "__main__":
    save()
