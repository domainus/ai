"""Exact probability of no missed statement, replacing only the shortlist tie coin."""
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from math import prod
from random import Random
from time import perf_counter

from . import cases, fold, foundry as f, motif as m, obstruction as o, preplan as p, teaching as t
from .domain import HERE, seed
from .pilot import digest


def alternatives(entries, column, fallback):
    """All entries survive the current set of bit tests. None means a rejected map."""
    if not entries:
        return fallback
    maximum = max(n for n, _ in entries)
    outcomes = [fallback if z is None else z[column] for n, z in entries if n == maximum]
    return sum(outcomes, Q())/len(outcomes)


def probabilities(graph, library, menu, key, rules, stats):
    """Evaluate many sketches on a common search tree with all previous premises available."""
    count = len(rules)
    overrides = (Q(1),)*count

    @lru_cache(None)
    def visit(g, budget):
        if library.match(g) is not None:
            return overrides
        if o.size(g) > cases.LIMIT:
            raise ValueError("fair analysis requires all roots within the case bound")
        if not budget:
            return (Q(),)*count
        path = cases.Problem(g).solve(menu, t.EXPERT, budget, key)
        if path is not None:
            cases.verify(g, path, budget)
        stats["raw_extra_cap"] += budget
        fallback = Q(path is not None)
        available = []
        for _, a, b in fold.partitions(g):
            for part, rest in ((a, b), (b, a)):
                for i in library.sizes.get((o.size(part), len(part)), ()):
                    h = library.facts[i].graph
                    delta = m.parity(part) ^ m.parity(h)
                    stats["maps"] += 1
                    if fold.align(part, h) is not None:
                        if delta:
                            raise ValueError("not invariant")
                        outcome = visit(rest, budget-1)
                    else:
                        outcome = None
                    available.append((delta, (o.size(part), outcome)))
        return tuple(alternatives([x for d, x in available if not sketch.separated(d)], j, fallback)
                     for j, sketch in enumerate(rules))

    return visit(graph, f.FUEL)


def school(key, record):
    original = record["record"]
    weights = [t.roster(z) for z in original["menus"]][6:12]
    roots = record["reset"]["origins"]
    course = [[o.shuffle(f.chain(root, i)[j].g, Random(seed(key, "shuffle", i, j)))
               for i, root in enumerate(roots)] for j in range(6)]
    if (record["reset"]["problems"] != f.fingerprint(course) or digest(record["reset"]) != record["lock"]
            or digest(original) != record["reset"]["teach"]):
        raise ValueError("mismatched study")
    return weights, course


def audit(record):
    key = record["seed"]
    menus, agenda = school(key, record)
    root = seed(key, "transfer")
    histories = record["record"]["teachers"]
    active = histories["one.live"]
    delayed = histories["one.static"]
    prefix = tuple(active[3]["words"])
    if prefix != tuple(delayed[3]["words"]):
        raise ValueError("different G4 learners")
    cohort = {"common": m.Sketch(prefix)}
    for w in combinations(m.ALPHABET, 3):
        cohort["".join(w)] = m.Sketch(prefix+("".join(w),))
    for a in ("live", "static"):
        for b in ("live", "static"):
            first = tuple(histories["one."+a][4]["words"])
            last = histories["one."+b][5]["words"][-1]
            cohort[a+"."+b] = m.Sketch(first+(last,))
    stats, index, grid = Counter(), p.Plan(), []
    rules = tuple(cohort.values())
    for j, group in enumerate(agenda):
        for i, g in enumerate(group):
            probs = probabilities(g, index, menus[j], seed(root, "search", j, i), rules, stats)
            grid.append(probs)
        for graph in group:
            if index.assume(graph) != len(index.facts)-1:
                raise ValueError("candidate repeated")
    if len(index.facts) != len(grid):
        raise ValueError("need distinct jobs")
    values, misses = {}, {}
    for name, row in zip(cohort, zip(*grid, strict=True), strict=True):
        values[name] = str(prod(row))
        if "." in name or name in ("common", "DHS", "DHP"):
            misses[name] = [[j, str(v)] for j, v in enumerate(row) if v != 1]
    return dict(probability=values, uncertain=misses, stats=stats)


if __name__ == "__main__":
    start = perf_counter()
    bits = (HERE/"matcher-6402.json").read_bytes()
    z = audit(json.loads(bits))
    z.update(input=sha256(bits).hexdigest(), seconds=perf_counter()-start)
    for name, row in z["uncertain"].items():
        print(name, z["probability"][name], row)
    print(z["stats"], z["seconds"])
    with (HERE/"ties-6402.json").open("x") as fd:
        json.dump(z, fd, separators=(",", ":"))
        fd.write("\n")
