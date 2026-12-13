"""Can contradictions between otherwise unproductive probes shorten proofs?"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import links, portfolio_test as pt, shortlist as h, shortlist_school as s, teaching as t
from .domain import HERE, seed
from .pilot import ATTEMPTS, digest
from .probe_review import compare

WORLDS, KEY, CAP = 3, 6801, 7
SOURCE = "shortlist-6702.json"


def inherited():
    return json.loads((HERE/SOURCE).read_bytes())["reset"]


def systems(bank):
    table = h.fit(bank, s.BASELINE)
    return {mode: (table, CAP, mode) for mode in ("agree", "survivor", "joint")}


def collect(dest):
    tic = perf_counter()
    hashes = {f.name: sha256(f.read_bytes()).hexdigest() for f in HERE.iterdir()
              if f.suffix in (".cpp", ".py") or f.name in (SOURCE, "LINKS.md")}
    banks = inherited()
    lock = digest([KEY, hashes, [systems(b) for b in banks]])
    print("frozen", lock, flush=True)
    rows = []
    with ProcessPoolExecutor(10) as workers:
        for j, bank in enumerate(banks):
            root = seed("conditional", KEY, j)
            graphs = t.panel(root, WORLDS, True, workers)
            rows.append(s.play(bank, graphs, root, systems(bank), workers, ATTEMPTS,
                               links.solve, links.verify))
    with dest.open("x") as f:
        json.dump(dict(hashes=hashes, lock=lock, rows=rows, seconds=perf_counter()-tic),
                  f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def read(data):
    banks = inherited()
    assert data["hashes"][SOURCE] == sha256((HERE/SOURCE).read_bytes()).hexdigest()
    assert data["lock"] == digest([KEY, data["hashes"], [systems(b) for b in banks]])
    tabs = [pt.recover(row, systems(b), len(t.RUNGS)*WORLDS)
            for row, b in zip(data["rows"], banks, strict=True)]
    return {name: np.vstack([tab[name] for tab in tabs]) for name in tabs[0]}


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--check", action="store_true")
    path = HERE/f"links-{KEY}.json"
    if not ap.parse_args().check:
        collect(path)
    data = json.loads(path.read_bytes())
    costs = read(data)
    print("seconds", data["seconds"], "checks", sum(x["checked"] for x in data["rows"]))
    for cap in (CAP-1, CAP):
        hits = {k: x <= cap for k, x in costs.items()}
        for name, metrics in pt.summary([hits]).items():
            print(name, cap, int(hits[name].sum()), [round(z["mean"]*100, 3) for z in metrics.values()],
                  metrics["1"]["d"], compare(hits[name], hits["agree"]))
        print("joint vs survivor", compare(hits["joint"], hits["survivor"]))
