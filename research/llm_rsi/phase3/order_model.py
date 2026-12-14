"""Frozen Qwen activations for questions about an order change."""

from hashlib import file_digest, sha256
from itertools import product
import json

import numpy as np

from . import factor_model as fm
from .domain import HERE
from .proposer import MODEL

CACHE = HERE/"artifacts"/"order-repair"
SHAPES = (2, 4, 3, 3, 3, 2, 2)
CONTEXT = tuple(product(*map(range, SHAPES)))
PROMPT = """A warehouse robot follows fixed routes. It pushes one crate one cell at a time and must be able to walk to the cell behind it. Its schedule got stuck. One repair would require push A before push B. Originally B ran first.
B closes the blocked group (1) or belongs to another crate (0): {}
When B ran, A was legal (0), blocked physically (1), needed one earlier event (2), or needed more (3): {}
B changed the accessible area (0 smaller, 1 unchanged, 2 larger): {}
Distance between the two destinations (0 adjacent, 1 within three, 2 farther): {}
A originally ran soon after B (0 within three pushes), later (1), or never (2): {}
B was its crate's last push: {}
B's destination is needed by A as support or destination: {}
Use 1 for yes. Should I try this precedence change to finish the entire job? Respond Yes or No."""


def save():
    if CACHE.exists():
        raise FileExistsError(CACHE)
    with (MODEL/"model.safetensors").open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    if digest != json.loads((HERE/"inventory.json").read_bytes())["model"]["weights_sha256"]:
        raise ValueError("unexpected weights")
    data, meta = fm.extract(CONTEXT, template=PROMPT)
    meta.update(weights=digest, sources={x: sha256((HERE/x).read_bytes()).hexdigest() for x in
                                        ("order_model.py", "factor_model.py", "factor_lora.py")})
    meta["activations"] = {k: sha256(v.tobytes()).hexdigest() for k,v in data.items()}
    CACHE.mkdir()
    with (CACHE/"last.npz").open("xb") as f:
        np.savez(f, **data)
    with (CACHE/"receipt.json").open("x") as f:
        print(json.dumps(meta, sort_keys=True), file=f)
    print(meta["model"], meta["tokens"], meta["direct_max"], meta["seconds"])


if __name__ == "__main__":
    save()
