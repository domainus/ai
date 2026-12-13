"""Oracle upper bounds for learning which region to query next."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import inquiry as a, link_screen, portfolio_test as pt, shortlist as h, shortlist_school as s
from . import teaching as t
from .domain import HERE, seed
from .pilot import ATTEMPTS, digest, measure

KEY, WORLDS, CAP = 6802, 2, 3
RULES = {
    "straight": (), "neighborhood": ("-4NU",), "common": ("-4NM",),
    "both": ("-4NU", "-4EU"), "pairs": ("-4NU", "-4NM"),
    "tied": ("-4SU",), "gain": ("-4PU",), "closed": ("-4CU",),
    "again": ("-4NU", "+3FU"), "discount": ("-4NU", "-4CU"),
    "spread": ("-4NV", "-4PU"), "extend": ("-4NV", "-4SU"),
    "mapped": ("-4NU", "-4SU"), "dual": ("-4PU", "-4PM"),
    "reply": ("-4SU", "-4SM"), "resolved": ("-4RU", "+4XU"),
}


def systems(bank):
    table = h.fit(bank, s.BASELINE)
    settings = {name: a.setup("TPPPC", terms) for name, terms in RULES.items()}
    settings["joint"] = a.setup(a.OLD)
    return {name: (table, CAP+1, conf) for name, conf in settings.items()}


def collect(path):
    tic = perf_counter()
    banks = link_screen.inherited()
    hashes = {f.name: sha256(f.read_bytes()).hexdigest() for f in HERE.iterdir()
              if f.suffix in (".cpp", ".py") or f.name in (link_screen.SOURCE, "INQUIRY.md")}
    lock = digest([KEY, hashes, [systems(b) for b in banks]])
    print("locked", lock, flush=True)
    rows = []
    with ProcessPoolExecutor(12) as pool:
        for j, bank in enumerate(banks):
            root = seed("inquiry", KEY, j)
            graphs = t.panel(root, WORLDS, True, pool)
            rows.append(s.play(bank, graphs, root, systems(bank), pool, ATTEMPTS, a.solve, a.verify))
            print(j, "checks", rows[-1]["checked"], flush=True)
    with path.open("x") as f:
        json.dump(dict(hashes=hashes, lock=lock, rows=rows, seconds=perf_counter()-tic), f,
                  separators=(",", ":"), allow_nan=False)
        f.write("\n")


def read(data):
    banks = link_screen.inherited()
    assert data["hashes"][link_screen.SOURCE] == sha256((HERE/link_screen.SOURCE).read_bytes()).hexdigest()
    assert data["lock"] == digest([KEY, data["hashes"], [systems(b) for b in banks]])
    tabs = []
    for row, bank in zip(data["rows"], banks, strict=True):
        runs = pt.recover(row, systems(bank), WORLDS*len(t.RUNGS))
        hits = {k: v <= CAP for k, v in runs.items()}
        hits["extra"] = runs["neighborhood"] <= CAP+1
        tabs.append(hits)
    return tabs


def ceiling(tabs, options):
    upper = pt.ceiling(tabs, options)
    every = [np.stack([t[k] for k in options]) for t in tabs]
    counts = np.concatenate([z.sum(axis=2).max(axis=0) for z in every])
    union = np.concatenate([z.any(axis=0).sum(axis=1) for z in every])
    return upper, measure(counts, t.RUNGS), measure(union, t.RUNGS)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--check", action="store_true")
    path = HERE/f"inquiry-{KEY}.json"
    if not ap.parse_args().check:
        collect(path)
    data = json.loads(path.read_bytes())
    rows = read(data)
    print("seconds", data["seconds"], "checks", sum(r["checked"] for r in data["rows"]))
    def report(name, values):
        print(name, [round(values[k]["mean"]*100, 3) for k in ("1", "4", "16")], values["1"]["d"])
    for name, result in pt.summary(rows).items():
        print(sum(int(r[name].sum()) for r in rows), end=" ")
        report(name, result)
    for choices in (list(RULES)[:5], list(RULES)):
        bank, graph, union = ceiling(rows, choices)
        print(len(choices), bank)
        report("graph", graph)
        report("union", union)
