"""Public questions about combining constructor and repair modules."""

from concurrent.futures import ThreadPoolExecutor
import json
from random import Random

import numpy as np

from . import experience as e
from .editor import START
from .recount_experience import decode


def menu(key, programs):
    repairs = []
    for j, src in enumerate(programs):
        child = list(src)
        for k in Random(e.seed("split", key, j)).sample(range(6, 12), 3):
            child[k] = START[k]
        repairs.append(tuple(child[6:]))
    return [p[:6]+repair for p in programs for repair in repairs]


def screen():
    d = json.loads((e.HERE/"selfplay-5801.json").read_bytes())
    traces = d["data"]["practice"]["traces"][:18]
    data = []
    with ThreadPoolExecutor(6) as pool:
        bench = e.Bench(e.Builder(), pool)
        for i, record in enumerate(traces):
            code = menu(i, decode(record))
            raw = bench.run(code, e.panel(e.seed("parts", i), "probe", 6), 1, "probe")
            data.append([raw[p][:, 0].tolist() for p in code])
    log = dict(origin=e.digest(traces), costs=bench.cost, errors=data)
    with (e.HERE/"parts-room.json").open("x") as f:
        print(json.dumps(log, separators=(",", ":"), sort_keys=True), file=f)


def inspect(x):
    table = (np.asarray(x) == 0).reshape(-1, 6, 6, 36).mean(-1)
    overall = table.mean(axis=(1, 2), keepdims=True)
    row, col = table.mean(2, keepdims=True), table.mean(1, keepdims=True)
    parts = [row-overall, col-overall, table-row-col+overall]
    var = [float((y*y).mean()) for y in parts]
    assert abs(sum(var)-float(((table-overall)**2).mean())) < 1e-12
    return var
