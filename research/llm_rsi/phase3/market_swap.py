"""Retrospective, public only. Intervene on the verified labels given to a new procedure."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import permutations
import json
from time import perf_counter

import numpy as np

from . import crew, market, market_monitor as mm, market_school as ms
from .domain import HERE, seed
from .market_program import label, learn, decode
from .market_trial import save
from .pilot import digest, measure

FACTORS = ("additional", "removed", "changed")


def choices(receipt):
    rows = iter(receipt["returned"])
    found = {j: tuple(next(rows)) for j,v in enumerate(receipt["outcomes"]) if v == "1"}
    if next(rows, None) is not None or len(found) != receipt["cost"][0]:
        raise ValueError("inconsistent accepted assignments")
    return found


def blend(before, after, mask):
    out = before.copy()
    if mask & 1:
        out.update({i: after[i] for i in after.keys()-before.keys()})
    if mask & 2:
        for i in before.keys()-after.keys():
            del out[i]
    if mask & 4:
        out.update({i: after[i] for i in after.keys() & before.keys()})
    return dict(sorted(out.items()))


def explain(values):
    """Average actual marginal changes over the six orders of the three interventions."""
    totals = dict.fromkeys(FACTORS, 0)
    for order in permutations(range(3)):
        mask = 0
        for j in order:
            nxt = mask | (1 << j)
            totals[FACTORS[j]] += int(values[nxt])-int(values[mask])
            mask = nxt
    if sum(totals.values()) != 6*(int(values[-1])-int(values[0])):
        raise ArithmeticError("non-telescoping intervention")
    return {k:str(Fraction(n, 6)) for k,n in totals.items()}


def refit(cases, code, verified):
    data = []
    for i, w in sorted(verified.items()):
        e = cases[i]
        if (len(w) != e.sheet.b or min(w) < 0 or max(w) >= len(e.sheet.f)
                or not e.sheet.matrix[list(w)].any(0).all()):
            raise ValueError("invalid witness in receipt")
        data.append((e.g, *market.sufficient(e.sheet, list(w))))
    return learn(code, data)


def inspect(pool, record, results):
    key = record["seed"]
    if digest(record) != results["lock"]:
        raise ValueError("not paired")
    cases = ms.panel(pool, seed(key, "rebuild"), ms.REBUILD)
    code = decode(record["draws"]["fresh"])
    added, groups = {}, {}

    def build(w):
        model = refit(cases, code, w)
        k = label(model)+"-2-0"
        if k not in results["scores"]:
            added[k] = model
        return k

    for mode in ("full", "small"):
        def archive(arm):
            name = record["snapshots"][mode+"/"+arm][-1]
            return choices(record["rebuilt"][name])
        after = archive("self")
        for arm in ("static", "first"):
            before = archive(arm)
            both = before.keys() & after.keys()
            ids = [build(blend(before, after, mask)) for mask in range(8)]
            common = [build({i:w[i] for i in both}) for w in (before, after)]
            for k, who in ((ids[0], arm), (ids[7], "self")):
                if k != results["series"][f"rebuild/{mode}/{who}"][-1]:
                    raise ValueError("refitted operator mismatch")
            sets = sum(set(before[i]) != set(after[i]) for i in both)
            ordered = sum(before[i] != after[i] for i in both)
            groups[f"{mode}/{arm}"] = dict(ids=ids, intersection=common, shared=len(both),
                additional=len(after)-len(both), removed=len(before)-len(both),
                changed_sets=sets, order_only=ordered-sets)

    # Additional reference. Supply the known assignment for every practice case.
    specs = market.specs(seed(seed(key, "rebuild"), "worlds"), ms.REBUILD)
    planted = {}
    for i, (e, spec) in enumerate(zip(cases, specs, strict=True)):
        s, p = market.Sheet.new(e.sheet.key, spec, 18, 4, 11+i%4)
        if not np.array_equal(e.sheet.matrix, s.matrix):
            raise ValueError("market mismatch")
        planted[i] = p.tolist()
    upper = build(planted)
    targets = mm.prepare(pool, key)
    def play(t):
        return [int(t.play(rule, 2, False)[:,0].sum()) for rule in added.values()]
    fresh = {k:dict(hits=v.tolist(), count=int(v.sum()), passes=measure(v, mm.RUNGS))
             for k,v in zip(added, np.array(list(pool.map(play, targets))).T, strict=True)}
    all_scores = results["scores"] | fresh
    for g in groups.values():
        for name in ("ids", "intersection"):
            g[name+"_counts"] = [all_scores[k]["count"] for k in g[name]]
        g["credit"] = explain(g["ids_counts"])
    return dict(groups=groups, constructed=upper, constructed_count=all_scores[upper]["count"],
                interventions=fresh, original=digest(results))


if __name__ == "__main__":
    t = perf_counter()
    r, h = [json.loads((HERE/f"market-{name}-7401.json").read_bytes()) for name in ("rules","hits")]
    crew.kernel()
    with ThreadPoolExecutor(8) as pool:
        info = inspect(pool, r, h)
    for name, row in info["groups"].items():
        print(name, row["ids_counts"], row["intersection_counts"], row["credit"])
    info["seconds"] = perf_counter()-t
    print("Privileged", info["constructed_count"], len(info["interventions"]), info["seconds"])
    save(HERE/"market-swap-7401.json", info)
