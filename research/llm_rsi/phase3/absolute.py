"""One-step, public substitution of the lesson objective at a frozen 5B history."""
from math import comb
import json

import numpy as np

from . import curriculum as t, relay


def conservative(delta, impact, count):
    """Worst multiplier for impact with iid ternary trials of known mean delta."""
    x = np.clip(delta, -1, 1)
    p = (1+x)/2
    binary = sum(np.sign(2*j-count)*comb(count, j)*p**j*(1-p)**(count-j)
                 for j in range(count+1))
    certain = np.sign(x)*(1-(1-np.abs(x))**count)
    return np.where(x*impact >= 0, binary, certain)


def ask(block, w, count, mode):
    if mode in ("gap", "self"):
        return block.fund(w, mode)
    mean = block.x@w/t.SCALE
    row = block.other[:, None, :]
    plus, minus = (mean[row, idx].mean(-1) for idx in (block.hi, block.lo))
    if mode == "midpoint":
        return (plus+minus).argmax(1)
    if mode != "value":
        raise ValueError("objective")
    gap = block.d@w/t.SCALE
    contrast = plus-minus
    return (plus+minus+conservative(gap, contrast, count)*contrast).argmax(1)


def check(record):
    offers = record["blocks"]["school"]
    app = t.application(record["blocks"]["application"])
    solved = np.array(record["monitor"]).sum(-1)
    blocks = relay.School(offers).blocks
    results = {}
    for k, count in t.LABELS.items():
        lab = np.split(t.labels(offers, "source", count), len(blocks))
        results[k] = {}
        for ctl in ("g0", "self", "first", "static", "flat", "wide", "source", "gap"):
            w = np.array(record["paths"][k][ctl][-1]["rule"]) if ctl != "g0" else t.INITIAL
            out = {}
            for mode in ("self", "gap", "midpoint", "value"):
                bag = [b.teach(ask(b, w, count, mode), y)
                       for b, y in zip(blocks, lab, strict=True)]
                pupils = np.vstack([student for student, y in bag])
                hits = [int(solved[np.arange(len(app)), t.choose(s*pupils, app)].sum())
                        for s in (1, -1)]
                out[mode] = (*hits, int(sum((y == 0).sum() for student, y in bag)))
            ref = record["checks"][k]["report"][ctl if ctl == "g0" else ctl+"6"]
            assert out["self"] == (ref["true"]["hits"], ref["reverse"]["hits"], ref["tied"])
            results[k][ctl] = out
    return results


if __name__ == "__main__":
    d = json.loads((t.e.HERE/"lesson-6101.json").read_bytes())
    for k, rows in check(d).items():
        for name, out in rows.items():
            print(k, name, *out.values())
