"""Frozen-data interventions and a per-start upper bound for whole-policy selection."""
import json

import numpy as np

from . import continuations, teaching as t
from .domain import HERE
from .pilot import digest, measure


def labels(batches, first):
    signals = np.array([[t.contrast(c) for c in z["costs"]]
                        for batch in batches for j, z in enumerate(batch["examples"])
                        if z is not None and j % len(t.RUNGS) >= first])
    a, b = signals[:, 0], signals[:, 1]
    return dict(strict=np.count_nonzero(signals, axis=(0, 2)).tolist(),
                gain=int(((a != 0) & (b == 0)).sum()), loss=int(((a == 0) & (b != 0)).sum()),
                flip=int((a*b < 0).sum()))


def first_move(rows, reset, cap):
    who = t.RESET_ORDER
    i = [who.index("initial"), who.index("self.6")]
    w = np.array([t.ROOT, rows[-1]["policies"]["self"]])
    x = np.array([a["x"] for a in reset["examples"]])
    costs = np.array([a["costs"] for a in reset["examples"]])[:, i]
    choices = np.argmax(x @ w.T, axis=1)
    selected = costs[np.arange(len(x))[:, None], :, choices]
    return dict(hits=(selected <= cap).sum(axis=0).tolist(),
                clipped_sum=selected.sum(axis=0).tolist())


def analyze(r):
    h = r["histories"]
    results = r["monitor"]["results"]
    assert digest(h) == r["freeze"]
    assert continuations.eligible(h["school"], results) == r["gate"]
    pooled = []
    for name, row in results.items():
        path = np.frombuffer(bytes.fromhex(row["paths"]), dtype=np.uint8).reshape(-1, 16)
        assert int(path.max()) <= h["systems"][name][1]+1
        hits = (path != 0).sum(axis=1)
        assert hits.tolist() == row["hits"] and measure(hits, t.RUNGS) == row["passes"]
        if not name.endswith(".pool"):
            pooled.append(path != 0)
    union = np.any(pooled, axis=0)
    out = dict(systems=len(pooled), union=int(union.sum()),
               max_pass=measure(union.sum(axis=1), t.RUNGS))
    for reg, rows in h["school"].items():
        reset = h["resets"][reg]
        for j, arm in enumerate(t.RESET_ORDER):
            w = reset["students"][arm]
            assert list(t.fit([(z["x"], z["costs"][j]) for z in reset["examples"]])) == w
        for j, arm in enumerate(t.ARMS):
            for i, row in enumerate(rows):
                samples = [(z["x"], z["costs"][j]) for a in rows[:i+1] for z in a["examples"]]
                assert list(t.fit(samples)) == row["policies"][arm]
        out[reg] = dict(all=labels(rows[1:], 0), hard=labels(rows[1:], 3),
                        teacher=first_move(rows, reset, t.REGIMES[reg]))
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads((HERE/"continuations-6301.json").read_bytes())), indent=2))
