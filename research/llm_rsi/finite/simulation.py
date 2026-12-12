"""Independent maximum-grade simulation for the finite-count certificate."""

from math import log, sqrt
from pathlib import Path

import numpy as np

from ..records import load, manifest, save, sha, write

HERE = Path(__file__).resolve().parent
TRIALS = 1_000_000
MASTER = 20261212


def selected(p, y, cap):
    """Compute winner probability by maximum grade, independently of the DP recurrence."""
    d = 3/8 - y/4
    f = d + 1/8
    high = p/32 + (1-p)*d
    accepted = 15*p/16 + (1-p)*f
    none = (1-accepted)**8
    q = none * (p/16) / (1-accepted)
    if cap:
        q += (1-none) * (15*p/16) / accepted
    else:
        no_top = (1-high)**8
        q += (1-no_top) * (p/32) / high + (no_top-none) * (29*p/32) / (accepted-high)
    if q.min() < -1e-14 or q.max() > 1+1e-14 or not np.isfinite(q).all():
        raise ArithmeticError("maximum-grade probability")
    return np.clip(q, 0., 1.)


def simulate(m, caps, trials=TRIALS):
    stream = np.random.Generator(np.random.PCG64([MASTER, m, caps]))
    counts = np.empty((10, trials), dtype=np.uint16)
    p = np.full(trials, .3227173711708407)
    y = (13*p-3)/10
    for g in range(10):
        counts[g] = stream.binomial(m, selected(p, y, g < caps))
        y = counts[g] / m
        p = (6 + 20*y + 13*p)/39
    return counts, int((p > .82).sum())


def run(directory):
    bounds = load(HERE / "bounds.json")
    directory.mkdir(parents=True, exist_ok=False)
    radius = sqrt(log(2*10/.01)/(2*TRIALS))
    rows = []
    for m in (64, 900):
        for caps in (0, 2, 3, 5, 10):
            counts, hits = simulate(m, caps)
            save(directory / f"{m}_{caps}.npz", counts=counts)
            rate = hits / TRIALS
            row = dict(m=m, caps=caps, hits=hits, rate=rate)
            if m == 64:
                lo, hi = [x/bounds["denominator"] for x in bounds["intervals"][str(caps)]]
                row.update(lower=lo, upper=hi, agrees=bool(lo <= rate + radius and hi >= rate - radius))
            print(row, flush=True)
            rows.append(row)
    return {"bound_sha256": sha(HERE / "bounds.json"), "source": sha(Path(__file__).resolve()),
            "numpy": np.__version__, "seed": MASTER, "trials_per_cell": TRIALS,
            "familywise_radius": radius, "rows": rows, "traces": manifest(directory)}


if __name__ == "__main__":
    write(HERE / "simulation.json", run(HERE / "artifacts" / "counts"))
