"""Fresh solver fits for public curator screens. No fitted solver crosses a client boundary."""

from math import comb

import numpy as np

from . import clinic, curator as c, network
from .domain import seed

SITES, REPEATS = 20, 16
WIDTHS = (12, 16, 20, 24, 32, 48, 64)


def clients(key, n, programs, truth, batch=8, long_cap=128, size=64, length=384):
    """Common graphs, noise and example tapes across rules. Return scored counts only."""
    if n % batch or long_cap < c.CAP:
        raise ValueError("client budget")
    start = c.digest(c.START)
    names = [*programs, "long"]
    hits = np.zeros((len(names), len(WIDTHS), n), np.int32)
    used, alt = np.zeros((2, len(names)), np.int64)
    alignment = np.zeros((len(names), n))
    for b in range(0, n, batch):
        key_b = ("curator-test", key, b)
        rng = np.random.default_rng(seed(key_b))
        reports = c.stream(key_b, batch, length, size)
        goal = c.unit(reports.combine(truth))
        models = np.stack([c.unit(reports.combine(w)) for w in programs.values()], axis=-1)
        alignment[:-1, b:b+batch] = np.einsum("bd,bdk->kb", goal, models)
        alignment[-1, b:b+batch] = alignment[names.index(start), b:b+batch]
        for j, m in enumerate(WIDTHS):
            x = rng.standard_normal((batch, SITES, m, size), dtype=np.float32)
            preferred = np.einsum("bsmd,bd->bsm", x, goal).argmax(2)
            graph = network.draw(rng, preferred, m, .91*m**(-2/(SITES-1)))
            noise = .15*rng.standard_normal((batch, REPEATS, SITES, m), dtype=np.float32)
            priority = np.zeros((batch, REPEATS, SITES), np.int32)
            views = (x.reshape(batch, -1, size)@models).reshape(batch, SITES, m, -1)
            for idx, label in enumerate(names):
                source = idx if label != "long" else names.index(start)
                order = np.argsort(-(noise+views[:, None, :, :, source]), axis=-1, kind="stable")
                cap = long_cap if label == "long" else c.CAP
                path, work = network.solve(graph, order, priority, cap)
                legal = path[:, :, 0] >= 0
                hits[idx, j, b:b+batch] = legal.sum(1)
                used[idx] += work.sum()
                alt[idx] += (legal & (path != preferred[:, None]).any(2)).sum()
    return {k:dict(**clinic.summarize(WIDTHS, hits[i], REPEATS), valid=hits[i].tolist(),
                   used=int(used[i]), alternatives=int(alt[i]), cosine=float(alignment[i].mean()))
            for i, k in enumerate(names)}


def numerators(cell):
    return np.array([sum(comb(REPEATS,k)-comb(REPEATS-h,k)
                         for row in cell["valid"] for h in row)
                     for k in (1,4,16)], dtype=np.int64)


def measure(cells, path, controls, swaps):
    scores = {name:numerators(cell) for name,cell in cells.items()}
    size = cells[path[0]]["total"]//REPEATS
    denom = np.array([size*comb(REPEATS,k) for k in (1,4,16)])
    best = np.max([scores[c] for c in controls],axis=0)
    margin = scores[path[-1]]-best
    up, causal = [], []
    for g in range(1,len(path)):
        now = scores[path[g]]
        if (now[:2] > scores[path[g-1]][:2]).all():
            up.append(g)
            if g in swaps and swaps[g] and all(
                    (now[:2] > scores[k][:2]).all() for k in swaps[g]):
                causal.append(g)
    depth = cells[path[-1]]["depth"][0]
    width = max(cells[k]["depth"][0] for k in controls)
    passed = (len(up)>=3 and len(causal)>=2 and (50*margin[:2]>=denom[:2]).all()
              and margin[2]>=0 and depth>width)
    return dict(growth=up, causal=causal, depth=depth, competitor=width,
                margin=(margin/denom).tolist(), passed=bool(passed))
