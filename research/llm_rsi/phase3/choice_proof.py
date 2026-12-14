"""Public replacement test. Distinguish copying a question from fitting its reward."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import rescue as r, rescue_trial as t
from .domain import seed, HERE

OUT = HERE / "winner-9217.json"


def bounds(ids, names, winner, proofs):
    """Use only the index of the earliest winner and its set of new moves."""
    if not np.array_equal(ids[winner], np.arange(len(winner))) or len(winner) != len(proofs):
        raise ValueError("one winner per problem")
    count = (proofs >= 0).sum(1)
    w = winner[ids]
    lower = np.isin(names, proofs[proofs >= 0]).astype(int)
    upper = np.maximum(0, count[ids] - (np.arange(len(ids)) < w))
    lower[winner] = count
    if (lower > upper).any():
        raise ValueError("contradictory winner")
    return lower, upper


def weighted(x, y, weight, scale=None):
    """Ridge with a free intercept. One unit of training mass per active task."""
    z = x - np.average(x, weights=weight, axis=0)
    if scale is None:
        scale = np.sqrt(np.average(z*z, weights=weight, axis=0)) + .02
    u = z / scale
    y0 = y - np.average(y, weights=weight)
    return np.linalg.solve(u.T@(weight[:,None]*u) + 80*np.eye(u.shape[1]), u.T@(y0*weight))/scale


def reroll(a, key):
    root, path = r.x.tight(key, 9, 29, 2048, True)
    live = r.x.inspect(root)[1] == 1
    known = r.d.frontier(9, path) >= 0
    i, j = np.nonzero(live & ~known)
    if not np.array_equal(np.nonzero(~known[live])[0], a.missing):
        raise ValueError("misaligned menus")
    proof, work = r.challenge(root, 29, i, j, ("reroll", key))
    counts = (proof & ~known[i]).sum(1)
    if not np.array_equal(counts > 0, a.gains > 0):
        raise ArithmeticError("changed feasibility")
    return counts, work


def study(key):
    start = perf_counter()
    a, b = r.room(key, 9, 29, 2048), r.room(key+1, 10, 32, 3072)
    new, work = reroll(a, key)
    x, y, ids = a.features, a.gains, a.id
    rng = np.random.default_rng(seed("winner", key))
    top, random = a.select(y), t.choose(a, "random", key)
    lo, hi = bounds(ids, a.missing, top, a.yields[top])
    if (lo > y).any() or (hi < y).any():
        raise ArithmeticError("bad reward bounds")
    tied = a.select(y + rng.random(len(y)))
    weights = 1/np.bincount(ids)[ids]
    hot = np.zeros_like(weights)
    hot[top] = 1
    scale = np.sqrt(np.average((x-np.average(x, weights=weights, axis=0))**2,
                               weights=weights, axis=0))+.02
    models = dict(random=t.learn([(a, random)]), best=t.learn([(a, top)]),
                  tied=t.learn([(a, tied)]), reroll=weighted(x[top], new[top], hot[top]),
                  random2=weighted(x[random], new[random], hot[top]),
                  best_fixed_scale=weighted(x[top], y[top], hot[top], scale),
                  imitate=weighted(x, hot, weights), full=weighted(x, y, weights),
                  lower=weighted(x, lo, weights), upper=weighted(x, hi, weights),
                  middle=weighted(x, (lo+hi)*.5, weights))
    for step in range(11):
        f = step/10
        models[f"mix{step}"] = weighted(x, y, (1-f)*weights + f*hot)
    if not np.allclose(models["best"], models["mix10"], atol=1e-10, rtol=1e-10):
        raise ArithmeticError("endpoints")
    score = {name:b.log(b.select(b.features@coef)) for name,coef in models.items()}
    rates = {k:v["chosen"]/v["tasks"] for k,v in score.items()}
    gap = rates["random"]-rates["best"]
    tests = dict(imitation=rates["imitate"]-rates["best"]>=.12,
                 reroll=gap>0 and rates["reroll"]-rates["best"]<.5*gap)
    return dict(keys=[key,key+1], train=dict(winner=a.log(top), random=a.log(random),
                reroll_winner=int(new[top].sum()), reroll_random=int(new[random].sum()),
                width=int((hi-lo).sum()), exact=int((lo==hi).sum()),
                changed=int((new[top]!=y[top]).sum()), full=int(y.sum()),
                table_nodes=[int(a.cost.sum()),int(work.sum()),int(b.cost.sum())]),
                pupils=score, tests=tests, elapsed=perf_counter()-start)


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    payload = {}
    for phase, key in (("development", 9214), ("fresh", 9216)):
        panel = study(key)
        print(phase, {k:v["chosen"] for k,v in panel["pupils"].items()}, panel["tests"], flush=True)
        payload[phase] = panel
    payload["hashes"] = {f:sha256((HERE/f).read_bytes()).hexdigest()
                         for f in ("WINNER.md", "choice_proof.py", *t.FILES)}
    with OUT.open("x") as out:
        print(json.dumps(payload, separators=(",", ":"), allow_nan=False), file=out)


if __name__ == "__main__":
    run()
