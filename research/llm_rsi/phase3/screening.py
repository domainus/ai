"""Reproduce the two public feasibility screens without new solver executions."""
import json

import numpy as np

from . import instruments as ins, programs as p


def describe():
    trial = json.loads((ins.e.HERE/"relearn-5901.json").read_bytes())
    public = trial["data"]["practice"]
    tasks = p.Exercises(5901, "practice", public)
    raw = np.array(public["errors"])
    scout = raw[..., :18].reshape(36, 36, 3, 6)
    utility = (raw[..., 18:] == 0).sum(-1)
    grade = (scout == 0).sum(-1)*1000-scout.sum(-1)
    ties = np.random.default_rng(40).random((500, 36, 36))

    def allocate(sizes):
        priority = ties
        for k, size in enumerate(sizes):
            chosen = (-priority).argsort(-1).argsort(-1) < size
            priority = np.where(chosen, grade[..., :k+1].sum(-1)+ties, -1e6)
        return float(utility[np.arange(36), priority.argmax(-1)].mean()/18)

    lens = json.loads((ins.e.HERE/"lens.json").read_bytes())
    assert lens["origin"] == ins.e.digest(public)
    x = np.array(lens["moments"])
    y = (raw == 0).sum(-1)
    own = x[:, 0, :, :, 1]
    _, b, area, live, recent, moves, distinct, repeat, uphill = np.moveaxis(x[:, 2], -1, 0)
    n, scale = np.array(ins.e.SIZES), moves.clip(min=1)
    features = np.stack([b == 0, -b, -recent/n, -moves/n, -repeat/scale, -uphill/scale,
                         distinct/scale, (area-live)/n], -1).mean(-2)

    def fit(width):
        z = features[:, :, :width]
        z = z-z.mean(1, keepdims=True)
        predictions = np.zeros_like(y, dtype=float)
        for k in range(6):
            train = np.arange(len(tasks.code))//6 != k
            X = z[train].reshape(-1, width)
            stdev = X.std(0)+.00001
            X = X/stdev
            Y = (y[train] - y[train].mean(1, keepdims=True)).ravel()
            w = np.linalg.solve(X.T@X+.01*len(X)*np.eye(width), X.T@Y)
            predictions[~train] = z[~train]@(w/stdev)
        return int(y[np.arange(len(y)), predictions.argmax(1)].sum())

    return dict(uniform=allocate((36,)), race=allocate((24, 8, 4)), own=float((own == 0).mean()),
                greedy=float((b == 0).mean()), basic=fit(2), trace=fit(8), total=y.size)


if __name__ == "__main__":
    print(describe())
