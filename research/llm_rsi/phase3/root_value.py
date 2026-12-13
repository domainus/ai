"""Sharp finite-panel value of knowing the host before picking a first type."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import comb
from time import perf_counter

import numpy as np

from . import autodidact as u, intervene, self_update as s
from .domain import HERE, seed
from .pilot import ATTEMPTS, KS, digest

KEY = 7003
COPIES = 12
SCHOOLS = 48
SIZES = s.RUNGS


def benefit(k):
    return np.array([comb(ATTEMPTS, k)-comb(ATTEMPTS-i, k) for i in range(ATTEMPTS+1)])


def report(records):
    """Optimize each endpoint independently. A group of copies shares one action."""
    output = {}
    for k in KS:
        table = benefit(k)
        costs, by_rung, controls = {}, [], {}
        for rec in records:
            scores = table[np.array(rec["hits"])]  # copies, rungs, roots
            sums = scores.sum(1)
            for pool in (1, 2, 3, 4, 6, COPIES):
                groups = sums.reshape(COPIES//pool, pool, -1).sum(1)
                costs[str(pool)] = costs.get(str(pool), 0) + int(groups.max(1).sum())
            by_rung.append(scores.sum(0).max(1))
            choices = dict(rec["picks"], extra=None)
            for name, ix in choices.items():
                panel = table[np.array(rec["extra"])] if ix is None else scores[:, :, ix]
                controls[name] = controls.get(name, 0)+panel.sum(0)
        unit = len(records)*COPIES*comb(ATTEMPTS, k)
        den = unit*len(SIZES)
        def stats(vector):
            return dict(points=int(sum(vector)), mean=float(sum(vector)/den),
                        d=max((s for s, v in zip(SIZES, vector, strict=True) if 2*v >= unit), default=0),
                        rung=vector.tolist())
        bounds = stats(sum(by_rung))
        baseline = {name: stats(c) for name, c in controls.items()}
        best = max(v["points"] for v in baseline.values())
        gap = costs[str(COPIES)]-best
        output[str(k)] = dict(points=costs, denominator=den, best_control=best,
                              max_gain=gap/den, clears_2pp=gap*50 >= den,
                              rung_bound=bounds["rung"], d_bound=bounds["d"], controls=baseline)
    return output


def sample(args):
    j, table = args
    task = intervene.build(seed(KEY, "structure", j), True)
    simple = int(task.x[:, 3].argmax())
    picks = dict(simple=simple, degree=int(np.argmax(task.x[:, 0])))
    picks.update({name: int(s.scores(task.x, w)) for name, w in table.items()})
    rows, extra = [], []
    for i in range(COPIES):
        cost = task.test(f"independent-{i}", SIZES, ATTEMPTS, u.CAP+s.BONUS)
        rows.append((cost <= u.CAP).sum(1).tolist())
        extra.append((cost[:, :, simple] <= u.CAP+s.BONUS).sum(1).tolist())
    return dict(picks=picks, hits=rows, extra=extra)


def run():
    start = perf_counter()
    practice, key = s.lesson(seed(KEY, "practice"), 24)
    table = {name: w for name, w in zip(u.CUES, s.study(practice, 4), strict=True)}
    lock = digest({n: w.tolist() for n, w in table.items()})
    with ProcessPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(sample, [(j, table) for j in range(SCHOOLS)]))
    return dict(key=KEY, practice=key, weights=lock, rows=records, results=report(records),
                seconds=perf_counter()-start)


if __name__ == "__main__":
    path = HERE/f"root-value-{KEY}.json"
    if path.exists():
        raise FileExistsError(path)
    value = run()
    with path.open("x") as out:
        print(json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False), file=out)
    for k, row in value["results"].items():
        print(k, row["points"], row["denominator"], row["max_gain"], row["d_bound"])
