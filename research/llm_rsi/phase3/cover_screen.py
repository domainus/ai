"""Public headroom before attempting a self-selecting portfolio."""
from itertools import combinations
import json
from time import perf_counter

import numpy as np

from . import cover_family as cf, cover_opt as opt
from .domain import HERE
from .pilot import digest


def maximum():
    results = []
    for b in (4, 6, 8, 10):
        for d, slack, kind in [(0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 1, 0), (2, 0, 1), (2, 0, 2)]:
            tasks = np.array([cf.pool(i, b, 5, 5, d, slack, kind) for i in range(128)])
            m = cf.table(tasks, b, cf.candidates(32))
            greedy, exact = opt.greedy(m, 4), opt.best_four(m)
            assert all(int(m[list(ids)].any(0).sum()) == n for n, ids in (greedy, exact))
            results.append(dict(b=b, d=d, slack=slack, kind=kind, greedy=greedy, exact=exact,
                                table=digest(m.tolist())))
    return results


def regression(table, slots, n):
    """One additional forced target beyond an incumbent's regression set."""
    rng = np.random.default_rng(164)
    tests = []
    while len(tests) < 100:
        old = rng.choice(len(table), slots, replace=False)
        m = table[:, rng.choice(table.shape[1], n, replace=False)]
        known = m[old].any(0)
        other = np.flatnonzero(~known & m.any(0))
        if not len(other):
            continue
        known[rng.choice(other)] = True
        tests.append((old, m[:, known]))
    exchange = sum(any(m[:, ~m[list(sub)].any(0)].all(1).any() for sub in combinations(old, slots-1))
                   for old, m in tests)
    return [int(exchange), sum(opt.exact(m, slots)[0] is not None for _, m in tests)]


def constrained(table, slots, n):
    rng = np.random.default_rng(n)
    live = table[:, table.sum(0) >= 2]
    inputs = np.stack([live[:, rng.choice(live.shape[1], n, replace=False)] for _ in range(96)])
    weights = cf.candidates(20)
    start = perf_counter()
    tests = cf.table(inputs, slots, weights)
    probe = perf_counter()-start
    runs = [cf.table(inputs, slots, np.repeat(weights[[j]], 6, axis=0)) for j in (0, 1)]
    start = perf_counter()
    oracle = [opt.exact(m, slots) for m in inputs]
    elapsed = perf_counter()-start
    solved = np.array([w is not None for w, _ in oracle])
    assert all(cf.check(m, slots, w) for m, (w, _) in zip(inputs, oracle) if w is not None)
    assert not (tests & ~solved).any() and not (np.vstack(runs) & ~solved).any()
    return dict(slots=slots, n=n, table=digest(inputs.tolist()), hand=tests[:4].sum(1).tolist(),
                four=int(tests[:4].any(0).sum()), union=int(tests.any(0).sum()),
                repeat=[int(r.any(0).sum()) for r in runs], exact=int(solved.sum()),
                nodes=[v for _, v in oracle], solver_seconds=probe, exact_seconds=elapsed)


def screen():
    results = maximum()
    x = cf.program_panel(6, 32, 288, 3)
    rec = [[k, n, *regression(x, k, n)] for k in (4, 6, 8) for n in (24, 48, 96, 192)]
    y = cf.program_panel(5, 48, 384, 6)
    runs = [constrained(y, k, n) for k in (4, 6, 8, 10) for n in (16, 32, 48, 64)]
    return dict(maximum=results, regression=rec, constrained=runs)


if __name__ == "__main__":
    record = screen()
    print("regression", record["regression"])
    print("hard", [(r["slots"], r["n"], r["four"], r["exact"]) for r in record["constrained"]])
    with (HERE/"cover-screen.json").open("x") as out:
        print(json.dumps(record, sort_keys=True, indent=1), file=out)
