"""Transfer a frozen selection procedure. No panel answers enter its weights."""

from functools import cache
import json
from math import comb

import numpy as np

from . import race_fit as fit, race_program as u, race_latin as latin

REPS = 16


@cache
def maps(name):
    t = latin.square(4, name)
    obs = latin.rows(t) @ np.array([16, 4, 1])
    least, local = latin.map_to_all(t)
    return obs, dict(ls=least, cycle=local, mix=(least+local)/2)


def programs():
    data = json.loads(fit.FILE.read_bytes())
    rule = data["rules"]
    result = {**u.FIXED, **{f"g{i}": w for i, w in enumerate(rule["live"][1:], 1)}}
    result.update({k: v[-1] for k, v in rule.items() if k != "live"})
    for i in (3, 5, 6):
        for k in ("fixed", "once", "lag"):
            result[k+str(i)] = data["records"][i-1]["live"]["swaps"][k]["value"]
    return result


def estimate(table, key, programs):
    """Return chosen cells and tests. Only the first 24 columns can affect choices."""
    rng = np.random.default_rng(key)
    n = len(table)*REPS
    labels, _ = u.indices(rng, n)
    group = np.repeat(np.arange(len(table)), REPS)
    pilots = rng.random((n, 24)).argsort(1)[:, :2]
    choices, errors, pred = {}, {}, {}
    r = np.arange(n)
    for name in ("cyclic", "binary"):
        obs, estimators = maps(name)
        where = labels[:, obs]
        y = -table[group[:, None, None], where[:, :, None], pilots[:, None, :]]
        mean = y.mean(2)
        hit = (y == 0).mean(2)
        if name == "cyclic":
            index = u.choose(u.design(y), np.broadcast_to(np.arange(64), labels.shape),
                             list(programs.values()))
            proxy = hit @ estimators["ls"].T
            for k, j in zip(programs, index.T, strict=True):
                choices[k] = labels[r, j]
                pred[k] = np.clip(proxy[r, j], 0, 1)
        for tag, weights in estimators.items():
            k = name+"_"+tag
            forecast = mean @ weights.T
            j = forecast.argmax(1)
            choices[k] = labels[r, j]
            pred[k] = np.clip((hit @ weights.T)[r, j], 0, 1)
            costs = table[group[:, None, None], labels[:, :, None], np.arange(24, table.shape[2])]
            errors[k] = float(np.mean((forecast+costs.mean(2))**2))
    return choices, errors, pred


def deployed(table, choices, hits):
    """Best of sixteen programs on the very same orders or graphs."""
    batch = np.arange(len(table))
    values = table[:, :, 24:]
    out = {}
    for name, ids in choices.items():
        costs = values[batch[:, None], ids.reshape(-1, REPS)]
        score = (costs == 0).mean() if hits else costs.mean()
        out[name] = dict(mean=float(score), cost=float(costs.mean()),
                         best=float(costs.min(1).mean()),
                         unique=sum(len(set(row)) for row in ids.reshape(-1, REPS)))
    return out


def rates(hit, levels):
    """Unbiased subset success rates from 16 exchangeable independent trials."""
    result = {}
    for k in (1, 4, 16):
        win = np.array([1-comb(REPS-i, k)/comb(REPS, k) for i in range(REPS+1)])
        per = win[hit.sum(1)].reshape(-1, len(levels)).mean(0)
        result[str(k)] = dict(mean=float(per.mean()), by_size=per.tolist(),
                              star=max((v for v, p in zip(levels, per) if p >= .5), default=0))
    return result
