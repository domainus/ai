"""Build new candidate solvers from terms in public Qwen programs, keeping the age bonus."""

from itertools import combinations
from random import Random
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

from . import experience as e
from .editor import START
from .recount_experience import decode

REPLACE = list(combinations((6, 8, 9, 10, 11), 3))


def options(key, sources):
    trials = []
    for j, words in enumerate(sources):
        for subset in Random(e.seed("edits", key, j)).sample(REPLACE, 6):
            child = words[:6]+tuple(words[k] if k in subset else START[k] for k in range(6, 12))
            trials.append(child)
    return trials


def source():
    return json.loads((e.HERE/"selfplay-5801.json").read_bytes())["data"]["practice"]["traces"][18:]


def screen():
    traces = source()
    data = []
    with ThreadPoolExecutor(6) as pool:
        bench = e.Bench(e.Builder(), pool)
        for i, record in enumerate(traces):
            code = options(i, decode(record))+[START]
            raw = bench.run(code, e.panel(e.seed("guard", i), "probe", 6), 1, "practice")
            data.append([raw[p][:, 0].tolist() for p in code])
    log = dict(origin=e.digest(traces), costs=bench.cost, errors=data)
    with (e.HERE/"protected.json").open("x") as f:
        print(json.dumps(log, separators=(",", ":"), sort_keys=True), file=f)


def summary(log):
    hits = np.asarray(log["errors"]) == 0
    pay = hits[:, :-1, :]
    for name, row in (("base", hits[:, -1]), ("menu", pay),
                      ("top", pay[np.arange(len(pay)), pay.sum(2).argmax(1)])):
        print(name, row.mean(), row.reshape(-1, 6).mean(0))
    w = pay[:, :, :18].sum(2).argmax(1)
    y = pay[np.arange(len(w)), w, 18:]
    print("select", y.mean(), y.reshape(-1, 6).mean(0))


if __name__ == "__main__":
    screen()
    summary(json.loads((e.HERE/"protected.json").read_bytes()))
