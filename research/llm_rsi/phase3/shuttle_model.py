"""Qwen3 descriptions of local routing options. Freeze through the last MLP input."""

from hashlib import file_digest, sha256
from itertools import product
import json

import numpy as np

from . import factor_model as fm
from .domain import HERE
from .proposer import MODEL

CACHE = HERE/"artifacts"/"shuttle-options"
SHAPES = (3,)*6
CONTEXT = tuple(product(*map(range, SHAPES)))
PROMPT = """On a rectangular grid, adjacent tokens may swap only if both get closer to their goals. Every token must reach its own goal. I need to rank a proposed exchange. Consider one participant. Call its direction of movement forward. All counts are clipped at 2, which means two or more.
Before this exchange, the token took {} forward steps and {} sideways steps.
After this exchange, it will still require {} forward steps and {} sideways steps.
At its current square, it has {} other possible exchanges.
At the next square, it has {} possible exchanges to continue.
Does this exchange look useful for a complete routing? Respond Yes or No."""


def save():
    if CACHE.exists():
        raise FileExistsError(CACHE)
    with (MODEL/"model.safetensors").open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    if digest != json.loads((HERE/"inventory.json").read_bytes())["model"]["weights_sha256"]:
        raise ValueError("unexpected weights")
    data, meta = fm.extract(CONTEXT, template=PROMPT)
    meta.update(weights=digest, sources={x: sha256((HERE/x).read_bytes()).hexdigest() for x in
                                        ("shuttle_model.py", "factor_model.py", "factor_lora.py")})
    meta["activations"] = {k: sha256(v.tobytes()).hexdigest() for k,v in data.items()}
    CACHE.mkdir()
    with (CACHE/"last.npz").open("xb") as f:
        np.savez(f, **data)
    with (CACHE/"receipt.json").open("x") as f:
        print(json.dumps(meta, sort_keys=True), file=f)
    print(meta["model"], meta["tokens"], meta["direct_max"], meta["seconds"])


if __name__ == "__main__":
    save()
