"""Score sensitivity and realized switches on double-reset public data."""

from itertools import combinations
import json

import numpy as np

from . import lessons as l, questions as q


def jacobian(context, menu):
    centered = 7*context-context.sum(axis=1, keepdims=True)
    return menu @ centered.reshape(-1, q.WIDTH).T


def same(x, y):
    xx, yy, dot = int(x @ x), int(y @ y), int(x @ y)
    return (xx == yy == 0) or (dot > 0 and dot**2 == xx*yy)


def margin(matrix, y):
    scores = matrix @ y.ravel()
    winner = int(scores.argmax())
    norm = np.abs(matrix[winner]-matrix).sum(1)
    radii = [(int(scores[winner]-s), int(n)) for s, n in zip(scores, norm) if n]
    return winner, min(radii, key=lambda r: r[0]/r[1], default=None)


def analyze(r):
    key = r["seed"]
    first = next((g for g, row in enumerate(r["history"]["edit"], 1) if row["choice"]), 0)
    recipes = [q.initial(key)]+[h["recipe"] for h in r["history"]["edit"]]
    x = q.features(recipes, l.encode(key, "support", r["support"]))
    test = q.features(recipes, l.encode(key, "query", r["query"]))
    y = np.array([s["credit"] for s in r["support"]])
    actual = np.array(r["hits"]).sum(-1)
    total = unchanged = moved = wins = losses = net = 0
    stable = [0, 0]
    for s, u, i in np.ndindex(len(y), len(actual), actual.shape[1]):
        mats = []
        picks = []
        for a, g in enumerate((first, len(recipes)-1)):
            matrix = jacobian(x[g, s], test[g, u, i])
            top, radius = margin(matrix, y[s])
            assert top == r["selection"]["choices"][f"Q{g}"][s][u][i]
            stable[a] += int(radius is None or radius[0] > 16*radius[1])
            mats.append(matrix)
            picks.append(top)
        for j, k in combinations(range(len(mats[0])), 2):
            unchanged += int(same(*(mat[j]-mat[k] for mat in mats)))
            total += 1
        old, new = picks
        delta = int(actual[u, i, new]-actual[u, i, old])
        moved += old != new
        wins += delta > 0
        losses += delta < 0
        net += delta
    return dict(pairs=total, changed=total-unchanged, selected=moved, wins=wins,
                losses=losses, gain=net, protected=stable)


if __name__ == "__main__":
    for p in sorted(l.e.HERE.glob("lessons-*.json")):
        print(p.name, analyze(json.loads(p.read_bytes())))
