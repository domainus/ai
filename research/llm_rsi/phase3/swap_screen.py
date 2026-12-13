"""Development screens on fresh public keys derived from retired 7201."""
import json
from random import Random

import numpy as np

from . import dispatch as ds, job_exchange as ex, swap_panel as sp
from .domain import seed
from .pilot import digest


def trial_key(i):
    return seed(7201, "repair dev", i)


def metric(x):
    return [int(x.sum()), int((x == 0).sum()), int((x <= 1).sum()), int(x.size)]


def priority():
    x, a, length, responses, restart = map(np.array, zip(*(ds.evaluate(trial_key(i)) for i in range(2048))))
    n = len(x)//2
    report = {"original": metric(length[n:]-ds.IDEAL), "restart": metric(restart[n:]-ds.IDEAL),
              "best72": metric(np.minimum(length[n:], responses[n:].min(1))-ds.IDEAL)}
    for name, basis in (("linear", x), ("quadratic", quadratic(x))):
        use = np.arange(2*ds.N)[:, None] < ds.N
        table = np.concatenate([basis*use, basis*(~use)], axis=-1)
        gain = np.maximum(0, length[:, None]-responses)
        w = sp.ridge(table[:n][a[:n]], gain[:n][a[:n]])
        scores = np.where(a[n:], table[n:]@w, -np.inf)
        picks = np.argsort(-scores, axis=1, kind="stable")[:, :3]
        best = np.take_along_axis(responses[n:], picks, axis=1).min(1)
        report[name] = metric(np.minimum(length[n:], best)-ds.IDEAL)
    return report


def quadratic(x):
    i, j = np.triu_indices(x.shape[-1])
    return x[..., i]*x[..., j]


def student(mode, examples, valid, rng):
    w, inv = np.zeros(sp.WIDTH), np.eye(sp.WIDTH)
    for case in examples:
        x = case.x
        if mode == "random":
            i = rng.randrange(len(x))
        elif mode == "gain":
            i = case.gains.argmax()
        elif mode == "rehearse":
            rows, _ = sp.options(w, inv, x, case.gains)
            i = valid.costs(valid.x@rows.T).sum(0).argmin()
        elif mode == "greedy":
            i = (x@w).argmax()
        elif mode == "bonus":
            i = (x@w+np.sqrt(((x@inv)*x).sum(1))).argmax()
        else:
            raise ValueError(mode)
        w, inv = sp.update(w, inv, x[i], case.gains[i])
    return w


def screen():
    cases = [sp.Case.full(trial_key(i)) for i in range(2048)]
    courses = [c for c in cases[:768] if len(c.x)]
    full, check = sp.Batch(cases[:1024]), sp.Batch(cases[1024:])
    linear = sp.ridge(full.x, full.gain)
    quad = sp.ridge(quadratic(full.x), full.gain)
    scores = {"restart": check.default, "load": check.costs(ex.hand(check.x)),
              "local": check.costs(sp.local(check.x)),
              "best": np.array([c.delay-int(c.gains.max()) if len(c.x) else c.restart
                                for c in cases[1024:]]),
              "linear": check.costs(check.x@linear), "quadratic": check.costs(quadratic(check.x)@quad)}
    out = {k: metric(v) for k, v in scores.items()}
    for n in [12, 48, 96]:
        summary = {}
        for mode in ["random", "gain", "greedy", "bonus", "rehearse"]:
            rows = []
            for i in range(8):
                rng = Random(i)
                valid = sp.Batch(cases[768+i*32:800+i*32])
                rows.append(student(mode, rng.sample(courses, n), valid, rng))
            costs = check.costs(check.x@np.array(rows).T)
            summary[mode] = [metric(c) for c in costs.T]
        out[n] = summary
    out["digest"] = digest([[c.x.tolist(), c.gains.tolist(), c.delay, c.restart] for c in cases])
    return out


if __name__ == "__main__":
    print(json.dumps(dict(priority=priority(), swaps=screen()), indent=1))
