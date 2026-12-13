"""A static plan may name unresolved earlier public statements, with no proof feedback."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from . import fold, foundry as f, obstruction as o, teaching as t
from .domain import seed


@dataclass(frozen=True)
class Statement:
    graph: tuple


class Plan(fold.Index):
    def assume(self, graph):
        if not self._record(Statement(graph)):
            raise ValueError("duplicate practice statement")


@lru_cache(8192)
def degree(g):
    return tuple(sorted(map(len, o.neighbors(g))))


class Matcher:
    def __init__(self, code):
        self.code = code
        self.errors = []

    def test(self, a, b):
        return self.code(a) == self.code(b)

    def reject(self, a, b):
        self.errors.append((a, b))


def candidate(g, index, menu, key, mode, stats, matcher):
    """Check a proof conditional on its named assumptions."""
    if mode not in f.ROUTES or (matcher and mode != "one"):
        raise ValueError("premise policy")
    p = fold.search(g, index, menu, t.EXPERT, f.FUEL, key, mode == "one", stats, matcher)
    if p is None:
        return None, f.FUEL, ()
    n, used = fold.replay(g, p, index.facts)
    if n % 2 != 1 or n > 1+2*f.FUEL:
        raise ValueError("invalid plan budget")
    return p, n//2, used


def remap(p, names):
    if p[0] == "cases":
        return p
    if p[0] == "call":
        return "call", names[p[1]], p[2]
    if p[0] != "fold":
        raise ValueError("plan format")
    return "fold", p[1], remap(p[2], names), remap(p[3], names)


def resolve(plans):
    """Topological elimination of every proof with an unresolved parent."""
    library, names, installed = fold.Library(), {}, []
    for i, (g, p, used) in enumerate(plans):
        ok = p is not None and all(j in names for j in used)
        if ok:
            names[i] = len(library.facts)
            if not library.add(fold.Fact(g, remap(p, names))):
                raise ValueError("duplicate fact")
        installed.append(ok)
    return library, installed


def plan(agenda, menus, key, mode, matcher=None):
    index, jobs = Plan(), []
    stats = Counter()
    for j, group in enumerate(agenda):
        for i, g in enumerate(group):
            p, cost, deps = candidate(g, index, menus[j], seed(key, "search", j, i),
                                      mode, stats, matcher)
            jobs.append((g, p, deps))
            stats["local"] += cost
            stats["provisional"] += p is not None
        for g in group:
            index.assume(g)
    lib, accepted = resolve(jobs)
    lost = 0
    rows = []
    for (g, p, deps), ok in zip(jobs, accepted, strict=True):
        if ok:
            cost = fold.replay(g, p, index.facts)[0]//2
        else:
            cost = f.FUEL
            lost += p is not None
        rows.append([cost, list(deps), ok, f.fingerprint(p)])
    totals = [sum(accepted[:j*len(agenda[0])]) for j in range(len(agenda)+1)]
    return lib, dict(limits=totals, blocked=lost, stats=stats, consumed=sum(x[0] for x in rows),
                     traces=rows)
