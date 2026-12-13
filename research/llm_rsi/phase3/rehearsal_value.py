"""Public, post hoc. Can a separate rehearsal predict the best first type?"""
import json

import numpy as np

from . import root_value as z
from .pilot import measure


def replay(rows, count=1):
    if not 1 <= count < z.COPIES:
        raise ValueError("need distinct rehearsal and target")
    held = []
    for record in rows:
        hits = np.asarray(record["hits"])
        for i in range(z.COPIES):
            # Rehearse on the next count versions, holding i out.
            examples = hits[(i+np.arange(1, count+1)) % z.COPIES]
            root = examples.sum((0, 1)).argmax()
            held.append(hits[i, :, root])
    return measure(held, z.SIZES)


if __name__ == "__main__":
    raw = json.loads((z.HERE/f"root-value-{z.KEY}.json").read_bytes())
    if z.report(raw["rows"]) != raw["results"]:
        raise ValueError("inconsistent aggregate")
    for n in (1, 2, 5, 11):
        print(n, replay(raw["rows"], n))
