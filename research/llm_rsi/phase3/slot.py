"""Extra within-stage controls for public paired deployment."""

from itertools import permutations
import json

import numpy as np

from . import transfer as t, rubric as r
from .probe import design


def differences(menus, columns):
    counts = np.stack([design(menu) for menu in menus])
    return counts[:, columns]-counts[:, :1]


def fit(x, y, z, penalty):
    d = x.reshape(-1, x.shape[-1])
    w = np.linalg.solve(d.T @ d+penalty*np.eye(d.shape[-1]), d.T @ y.ravel())
    return (z @ w).argmax(-1)


def stage(record):
    train, raw = t.unpack(record["practice"], True)
    test, _ = t.unpack(record["reset"], False)
    jury = (raw[..., 6:] == 0).sum(-1).reshape(-1, 2, 13)
    predictions, results = [], []
    fold = np.arange(len(train))//6
    for h, indexes in enumerate(([0, *range(1, 7)], [0, *range(7, 13)])):
        x, z = differences(train, indexes), differences(test, indexes)
        y = jury[:, h, indexes]
        gain = y-y[:, :1]
        candidates = {}
        for penalty in (1, 4, 16, 64, 256):
            total = 0
            for g in range(6):
                j = fit(x[fold != g], gain[fold != g], x[fold == g], penalty)
                total += int(np.take_along_axis(y[fold == g], j[:, None], -1).sum())
            candidates[penalty] = total
        best = max(candidates, key=candidates.get)
        predictions.append(np.array(indexes)[fit(x, gain, z, best)])
        results.append(dict(held_out=candidates, penalty=best))
    choices = np.stack(predictions, axis=-1)
    hits = np.take_along_axis(np.asarray(record["hits"]), choices[..., None, None], 2)
    return dict(folds=results, choices=choices.tolist(), hits=int(hits.sum()),
                passes=t.e.measure(hits, t.e.SIZES))


def contributions(record):
    _, raw = t.unpack(record["reset"], False)
    a = np.array(record["hits"]).sum(-1)
    paths = record["paths"]["edit"]
    bank = [r.INITIAL]+[p["rule"] for p in paths]+[record["paths"]["scratch"][-1]["rule"]]
    x = r.features(raw)
    # One additional row implements the fixed lexicographic rank.
    bound = int(raw.sum(-1).max())+1
    bank.append([bound if name == "hits" else int(name == "residual") for name in r.FIELDS])
    # Permuting reports only permutes their feature rows, signed ranks included.
    order = np.array(list(permutations(range(6))))
    earned = np.zeros((len(bank), 2, len(order)), dtype=np.int64)
    for h, lo in enumerate((1, 7)):
        slots = np.broadcast_to(np.arange(13), (len(order), 13)).copy()
        slots[:, lo:lo+6] = order+lo
        z = x[:, h, :, :][:, slots, :]
        picks = r.select(bank, z)
        earned[:, h] = np.take_along_axis(a[:, h][None], picks, axis=2).sum(1)
    names = [f"G{g}" for g in range(len(bank)-2)]+["scratch", "fixed"]
    assert earned[:, :, 0].tolist() == [record["result"]["scores"][g]["by_stage"] for g in names]
    return earned[..., 0]-earned.mean(-1)


def shuffled(record):
    return contributions(record).sum(-1)/record["result"]["starts"]


if __name__ == "__main__":
    for p in sorted(t.e.HERE.glob("transfer-*.json")):
        data = json.loads(p.read_bytes())
        print(p.name, stage(data), shuffled(data))
