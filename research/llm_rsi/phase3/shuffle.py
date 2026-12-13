"""Exact public wrong-credit control. Permute all seven positions jointly over menus."""

from itertools import permutations, product
import json

import numpy as np

from . import lessons as l, questions as q


def reassigned(x, y, test, hits, by_width=False):
    if by_width:
        options = [list(permutations((j, j+1))) for j in (1, 3, 5)]
        order = np.array([[0, *a, *b, *c] for a, b, c in product(*options)])
    else:
        order = np.array(list(permutations(range(7))))
    labels = np.take(q.centered(y), order, axis=-1)
    weights = np.einsum("smjc,smct->sjt", labels, x)
    scores = np.einsum("sjt,umct->sjumc", weights, test)
    picks = scores.argmax(-1)
    totals = np.take_along_axis(hits[None, None], picks[..., None], axis=-1).sum((0, 2, 3, 4))
    return totals


def analyze(r, by_width=False):
    key = r["seed"]
    answers = [q.initial(key)]+[row["recipe"] for row in r["history"]["edit"]]
    x = q.features(answers, l.encode(key, "support", r["support"]))
    test = q.features(answers, l.encode(key, "query", r["query"]))
    y = [b["credit"] for b in r["support"]]
    hits = np.asarray(r["hits"]).sum(-1)
    denom = len(x[0])*hits.shape[0]*hits.shape[1]*len(l.e.SIZES)*6*l.e.ATTEMPTS
    out = []
    for g in range(len(answers)):
        z = reassigned(x[g], y, test[g], hits, by_width)
        assert z[0] == sum(r["result"]["scores"][f"Q{g}"]["hits"])
        out.append(dict(real=int(z[0]), sum=int(z.sum()), permutations=len(z), starts=denom,
                        advantage=float((z[0]-z.mean())/denom)))
    return out


if __name__ == "__main__":
    for p in sorted(l.e.HERE.glob("lessons-*.json")):
        print(p.name, analyze(json.loads(p.read_bytes())))
