"""Test the first unsafe width with the exact (middle count, tie coin) sufficient statistic."""

from math import log, sqrt

import numpy as np

from ..policy import rng
from ..records import save, write
from .design import SEEDS
from .panels import BAD, CUTS, ROBUST, TICKS, counts

TRIALS = 2**22
WIDTHS = (63, 64, 65)
BLOCK = 8192


def all_wrong(folder):
    ids = []
    for seed in SEEDS:
        with np.load(folder/str(seed)/"initial.npz", allow_pickle=False) as data:
            error = ~data["valid"][:, :65, 0].any(-1)
        ids.extend((seed, int(i)) for i in np.flatnonzero(error))
    return np.array(ids, dtype=int).reshape(-1, 2)


def block(stream, rows):
    # Conditional on the chosen slate, all candidates are wrong.
    count = counts(stream, (rows, 65), BAD)
    admitted = stream.integers(TICKS, size=count.shape, dtype=np.int64) < CUTS[count]
    symbols = np.where(count == 174, 2, count-24)
    code = symbols | (admitted.astype(np.uint8) << 2)
    outcomes = np.stack([admitted[:, :n].any(-1) for n in WIDTHS], axis=1)
    return code, outcomes


def decision(outcomes):
    tol = sqrt(log(2*len(WIDTHS)/.01)/(2*len(outcomes)))
    stats = []
    for j, n in enumerate(WIDTHS):
        expected = float(1-(1-ROBUST.f)**n)
        hits = int(outcomes[:, j].sum())
        actual = hits/len(outcomes)
        ordered = (n == 64) or (n == 63 and actual < .10) or (n == 65 and actual > .10)
        stats.append({"n": n, "hits": hits, "expected": expected, "observed": actual,
                      "pass": ordered and abs(actual-expected) <= tol})
    return {"checks": stats, "trials": len(outcomes), "tolerance": tol,
            "pass": all(x["pass"] for x in stats)}


def run(folder, *, trials=TRIALS):
    out = folder/"pressure"
    out.mkdir()
    ids = all_wrong(folder)
    if not len(ids):
        write(out/"report.json", {"pass": False, "trials": 0, "slates": 0})
        return
    stream = rng("c4-width-test")
    # Trial i uses ids[i % len(ids)]. Conditional grade laws coincide identically.
    trace = np.lib.format.open_memmap(out/"codes.npy", mode="w+", dtype=np.uint8, shape=(trials, 65))
    outcomes = np.empty((trials, 3), bool)
    for start in range(0, trials, BLOCK):
        stop = min(start+BLOCK, trials)
        trace[start:stop], outcomes[start:stop] = block(stream, stop-start)
    trace.flush()
    del trace
    save(out/"decisions.npz", ids=ids, outcomes=outcomes)
    write(out/"report.json", {**decision(outcomes), "slates": len(ids)})
