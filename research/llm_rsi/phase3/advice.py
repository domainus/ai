"""Public 9B replay. Separate the cost of advice from the information it supplies."""

from fractions import Fraction
from itertools import product
import json
from math import ceil

import numpy as np

from . import instruction as learn, plan_test as review, proof_tape as tasks
from .domain import HERE
from .pilot import digest


def load(record):
    return tasks.prepare(np.array(record["features"], float), np.array(record["costs"]))


def unpriced(db, recipe, cap):
    """Select with zero cost differences. Fit using only the newly selected true costs."""
    w = np.zeros_like(db.scale)
    w[:, 0] = db.scale[:, 0]/6
    shadow = w.copy()
    pairs = []
    for j, code in enumerate(recipe):
        i, z, v = learn.choose(db.x[:, 4*j:4*j+4], shadow, code)
        y = db.query(j, i, cap)
        shadow -= v*(shadow*z).sum(axis=1)[:, None]
        w += v*(y[:, 0]-y[:, 1]-(w*z).sum(axis=1))[:, None]
        pairs.append(i)
    return (db.target*w[:, None, None]).sum(axis=-1), np.stack(pairs, axis=1)


def compare(db, res, cap):
    codes = res["results"]["live"]["recipe"]
    nominal, sets = learn.rank(db, codes, cap)
    planned, alt = unpriced(db, codes, cap)
    original, _ = review.supplies(nominal, db.costs, 7)
    blind, _ = review.supplies(planned+db.center[:, None, None, 0]/6, db.costs, 7)
    if np.packbits(original).tobytes().hex() != res["results"]["live"]["mask"]:
        raise ArithmeticError("wrong ordering")
    return dict(offer_changes=int((sets != alt).any(axis=-1).sum()),
                gains=int((original & ~blind).sum()), losses=int((~original & blind).sum()),
                blind=int(blind.sum()), live=int(original.sum()))


def permute(db, recipe, cap, fixed=False):
    """All six sign coins. Restore information carried only by the earlier purchases separately."""
    initial = np.zeros_like(db.scale)
    initial[:, 0] = db.scale[:, 0]/6
    def scale(w):
        return (db.target*w[:, None, None]).sum(axis=-1)+db.center[:, None, None, 0]/6
    def play(signs):
        w, true = initial.copy(), initial.copy()
        for j, word in enumerate(recipe):
            i, z, v = learn.choose(db.x[:, 4*j:4*j+4], true if fixed else w, word)
            y = db.query(j, i, cap)
            d = y[:, 0]-y[:, 1]
            true += v*(d-(true*z).sum(axis=1))[:, None]
            w += v*(signs[j]*d-(w*z).sum(axis=1))[:, None]
        return int(review.supplies(scale(w), db.costs, 7)[0].sum())
    return dict(null=play([0]*6), genuine=play([1]*6),
                sum_over_64=sum(play(s) for s in product((-1, 1), repeat=6)))


def ceiling(db):
    def hits(costs, b):
        finished = (np.cumsum(costs, axis=-1) <= b).sum(axis=-1)
        return int((finished*(finished-1)//2).sum())
    ordered = np.take_along_axis(db.costs, np.argsort(db.target[..., 0], axis=-1, kind="stable"), axis=-1)
    ready = hits(np.sort(db.costs, axis=-1), 7)
    base = hits(ordered, 7)
    extra = hits(ordered, 8)-base
    population = 6*db.costs.shape[0]*db.costs.shape[1]
    result = dict(offers=population, vertex={str(b): hits(ordered, b) for b in range(7, 11)},
                  hindsight=ready, thresholds={})
    for c in (3, 7):
        free = Fraction(ready-base)
        fee = 12*c*extra
        result["thresholds"][str(c)] = [int(fee//free)+1, ceil(fee/(free-Fraction(population, 50)))]
    return result


def replay(record):
    public = record["public"]
    if digest(public) != record["frozen"]:
        raise ValueError("edited history")
    dev, reset = load(record["dev"]), load(record["transfer"])
    offers = [[s[:-1] for s in m["raw"]] for m in public["attempts"]]
    result = dict(limit=ceiling(reset))
    for c in review.CAPS:
        state = {a: review.fit(dev, c, offers, a) for a in review.ARMS}
        report = review.evaluate(reset, c, state)
        # The original Pool forecast spent z-scores as split counts. Recover it
        # separately while checking every realized order, mask and decision.
        pool = report["results"]["pool"]
        corrected = pool["forecast_gap"]
        _, old = review.supplies(reset.target[..., 0], reset.costs, pool["budget"])
        pool.update(forecast=float(old.mean()), forecast_gap=float(old.mean()-pool["passes"]["1"]["mean"]))
        if (digest(state) != digest(public["histories"][str(c)]) or
                digest(report) != digest(record["decision"][str(c)])):
            raise ValueError("failed replay")
        result[str(c)] = compare(reset, report, c)
        result[str(c)]["corrected_pool_gap"] = corrected
        for arm in ("live", "g0", "static", "first", "flat"):
            entry = report["results"][arm]
            u = permute(reset, entry["recipe"], c)
            v = permute(reset, entry["recipe"], c, fixed=True)
            if u["genuine"] != entry["hits"] or v["genuine"] != u["genuine"]:
                raise ArithmeticError("factual mismatch")
            result[str(c)][arm+"_swaps"] = [u["null"], v["null"], u["genuine"],
                                             u["sum_over_64"], v["sum_over_64"]]
    return result


if __name__ == "__main__":
    print(json.dumps(replay(json.loads((HERE/"instruction-6501.json").read_bytes()))))
