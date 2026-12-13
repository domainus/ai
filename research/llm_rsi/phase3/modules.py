"""Controlled attribution. Only one module is replaceable in each deployment."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import lessons as l
from .domain import INITIAL
from .editor import START

GREEDY = START[:6] + INITIAL


def patches(donors):
    return ([GREEDY]+[d[:6]+GREEDY[6:] for d in donors]
            + [GREEDY[:6]+d[6:] for d in donors])


def plug(code):
    """Return two real solvers with the other stage supplied by the host."""
    return tuple(code[:6])+START[6:], START[:6]+tuple(code[6:])


def upper(returns):
    """Last axes are the two settings and competing solver edits."""
    a = np.asarray(returns)
    if a.shape[-2] != 2:
        raise ValueError("expected two tasks per instance")
    independent = a.max(-1).sum(-1)
    common = a.sum(-2).max(-1)
    return independent, common


def screen(single=False):
    """How much room does the task pair leave for choosing different edits?"""
    here = l.e.HERE
    src = (here/"lessons-5601.json").read_bytes()
    r = json.loads(src)
    lock = sha256(src).hexdigest()
    blocks = []
    start = perf_counter()
    with l.e.ThreadPoolExecutor(6) as pool:
        bench = l.e.Bench(l.e.Builder(), pool)
        for g, block in enumerate(r["practice"][:3]):
            records = []
            for i, menu in enumerate(l.menus(r["seed"], "practice", g, block)):
                if single:
                    menu = patches(l.decode(block["donors"][i]))
                graphs = l.e.panel(l.e.seed("module-room", g, i), "screen", 6)
                programs = list(zip(*map(plug, menu), strict=True))
                data = bench.run([p for row in programs for p in row], graphs, 1, "screen")
                records.append([[int((data[p] == 0).sum()) for p in row] for row in programs])
            blocks.append(records)
    hits = np.array(blocks)
    independent, common = upper(hits)
    record = dict(source=lock, hits=blocks, best=int(independent.sum()),
                  common=int(common.sum()), starts=2*36*l.e.N*len(blocks),
                  cost=bench.cost, seconds=perf_counter()-start)
    out = "patch-room.json" if single else "module-room.json"
    with (here/out).open("x") as f:
        json.dump(record, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    print("means", hits.mean((0, 1, 3))/36, "best",hits.max(-1).mean((0, 1))/36,
          "common",record["common"], "separate",record["best"], "starts",record["starts"],
          "gaps", (independent-common).tolist())


if __name__ == "__main__":
    screen()
