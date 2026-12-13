"""One public resource-allocation screen. No controller is trained."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

from . import cases, foundry, irreducible as ir, obstruction as o, teaching
from .domain import seed, HERE
from .opportunity import compare
from .pilot import digest

BUDGET = 7
ORDERS = (21, 24, 28, 32)
KEY = 6500


def prepare(info):
    i, n = info
    return ir.draw(seed(KEY, "project", i, n), n, True).g


def panel(i, graphs):
    rows, lengths, proofs = [], [], sha256()
    for j, g in enumerate(graphs):
        task = cases.Problem(g)
        costs = []
        for r in range(16):
            path = task.solve(foundry.HAND, teaching.EXPERT, BUDGET, seed(KEY, i, j, r))
            if path is not None:
                cases.verify(g, path, BUDGET)
            costs.append(len(path) if path is not None else BUDGET+1)
            proofs.update(repr(path).encode())
        rows.append(costs)
        lengths.append(o.size(g))
    return dict(graphs=digest(graphs), order=lengths, proofs=proofs.hexdigest(),
                tickets=rows, value=compare(rows, BUDGET))


def run():
    clock = perf_counter()
    with ProcessPoolExecutor(10) as pool:
        cases.kernel()
        data = pool.map(prepare, [(i, n) for i in range(24) for n in ORDERS])
        panels = [panel(i, [next(data) for n in ORDERS]) for i in range(24)]
    totals = {k: sum(p["value"][k] for p in panels) for k in panels[0]["value"]}
    print(totals, {k: round(v/totals["denominator"], 5) for k, v in totals.items()})
    print("certificates", sum(t <= BUDGET for p in panels for r in p["tickets"] for t in r))
    result = dict(seed=KEY, seconds=perf_counter()-clock, panels=panels, totals=totals,
                  code={f: sha256((HERE/f).read_bytes()).hexdigest() for f in
                        ("HEADROOM.md", "opportunity.py", "headroom.py", "cases.py",
                         "foundry.py", "branch.cpp", "teaching.py", "irreducible.py",
                         "domain.py", "obstruction.py", "wheels.py", "refutation.py", "pilot.py")})
    with (HERE/"headroom-6500.json").open("x") as f:
        print(json.dumps(result, sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    run()
