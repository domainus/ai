"""Search experiments on first-token probabilities only. No programs are graded here."""

from math import log, log1p, prod, sqrt

import numpy as np

from ..policy import rng
from ..prepare import require
from ..records import save
from ..signed.stress import semantic
from .decode import invert
from .design import CANDIDATE, K, SEEDS
from .routing import sample

DEN, REPS = 1 << 28, 128
ROUTES = ("spread", "reveal", "iid")


def inputs(folder, seed, g):
    root = folder/str(seed)
    with np.load(root/(f"{CANDIDATE}_{g}.npz" if g else "initial.npz"), allow_pickle=False) as f:
        p = semantic(f["path_logits"][:, 0].astype(np.float64))
    require(p.shape == (63, 8) and np.isfinite(p).all(), "first position")
    tickets = np.floor(DEN*p).astype(np.int64)
    remainder = DEN-tickets.sum(1)
    require(((remainder >= 0) & (remainder <= 8)).all(), "rounding budget")
    tickets[np.arange(len(p)), p.argmax(1)] += remainder
    if not g:
        with np.load(root/"favorite.npz", allow_pickle=False) as f:
            require(np.array_equal(tickets.argmax(1), f["favorite"]), "wrong initial mode")
    return tickets


def trial(seed, g, tickets):
    return {name: sample(name, np.repeat(tickets, REPS, 0), rng("c16-lists", seed, g, name))[0]
            for name in ROUTES}


def archive(folder):
    dest = folder/"pressure"
    dest.mkdir()
    for seed in SEEDS:
        for g in range(K+1):
            tickets = inputs(folder, seed, g)
            save(dest/f"{seed}_{g}.npz", tickets=tickets, **trial(seed, g, tickets))


def replay(record, seed, g, tickets):
    require(set(record) == {"tickets", *ROUTES} and record["tickets"].dtype == np.int64
            and np.array_equal(record["tickets"], tickets), "list archive")
    indices = np.repeat(np.arange(len(tickets)), REPS)
    for name in ROUTES:
        stream = rng("c16-lists", seed, g, name)
        actions, _, _ = invert(stream, name, tickets, indices)
        require(record[name].dtype == np.uint8 and np.array_equal(actions, record[name]), "list replay")


def missing_loss(c, kind):
    """Index by missing count and whether the missing set contains the favorite."""
    def divergence(b):
        if kind == "kl":
            return 2*log1p(2/b)
        if kind == "hellinger":
            return 8/(sqrt(b+2)+sqrt(b))**2
        raise ValueError("invalid divergence")

    gain = divergence(1)
    favorite = divergence(1+c)
    full = 7*(7*gain+favorite)
    lost = np.zeros((9, 2))
    for m in range(2, 9):
        for absent in (0, 1):
            separate = 7*((m-absent)*gain+absent*favorite)
            merged = m*(8-m)*divergence(m+absent*c)
            lost[m, absent] = (separate-merged)/full
    return lost


def expected(row):
    """Independent exact integer completeness formulas for a single eight-label law."""
    w = sorted(map(int, row))
    required = sum(max(0, DEN-8*k) for k in w)
    low, rem = divmod(required, DEN)
    spread = max(0, min(DEN, 2*DEN-required))/DEN
    rate = min([420*DEN]+[(420//(k-1))*8*sum(w[:k]) for k in range(2, 9)])
    iid = 40320*prod(w)+20160*sum((DEN-v)*prod(w[:i]+w[i+1:]) for i, v in enumerate(w))
    return low, rem/DEN, spread, rate/(420*DEN), iid/DEN**8


def observations(values, h, costs):
    missing = 7-(np.diff(np.sort(values), axis=1) != 0).sum(1)
    absent = (values != h[:, None]).all(1).astype(int)
    return dict(complete=float((missing <= 1).mean()),
                **{name: float(table[missing, absent].mean()) for name, table in costs.items()})


def checkpoint(folder, g):
    results = []
    for seed in SEEDS:
        law = inputs(folder, seed, g)
        with np.load(folder/"pressure"/f"{seed}_{g}.npz", allow_pickle=False) as f:
            record = dict(f)
        replay(record, seed, g, law)
        results.append(record)
    rows = np.concatenate([a["tickets"] for a in results])
    h = np.repeat(rows.argmax(1), REPS)
    terms = [expected(row) for row in rows]
    low = np.array([row[0] for row in terms])
    f = np.array([row[1] for row in terms])
    costs = {key: missing_loss(4+5*g, key) for key in ("kl", "hellinger")}
    minimal = {k: float(((1-f)*v[low, 0]+f*v[low+1, 0]).mean()) for k, v in costs.items()}
    threshold = sqrt(log(2*63/.01)/(2*len(h)))+1e-10
    stats, checks = {}, []
    for j, name in enumerate(ROUTES):
        tape = np.concatenate([a[name] for a in results])
        obs = observations(tape, h, costs)
        pred = {"complete": float(np.mean([row[j+2] for row in terms])), **minimal}
        stats[name] = obs
        for key in pred:
            lower = name != "spread" and key != "complete"
            error = pred[key]-obs[key]
            ok = (error if lower else abs(error)) <= threshold
            checks.append(dict(route=name, metric=key, observed=obs[key], prediction=pred[key],
                               lower_only=lower, passed=bool(ok)))
    gaps = {k: stats["reveal"][k]-stats["spread"][k] for k in stats["spread"]}
    ok = all(x["passed"] for x in checks) and (g != 1 or (gaps["complete"] >= .03 and gaps["kl"] >= .005))
    return {"g": g, "n": len(h), "checks": checks, "threshold": threshold, "differences": gaps, "pass": ok}


def measure(folder):
    rows = [checkpoint(folder, g) for g in range(K+1)]
    return {"rows": rows, "groups": len(ROUTES)*sum(row["n"] for row in rows),
            "grade_decisions": 0, "pass": len(rows) == 7 and all(row["pass"] for row in rows)}
