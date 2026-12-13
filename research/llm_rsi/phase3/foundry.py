"""Public workloads for a solver that compiles its own new inference rules."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from random import Random

from . import cases, fold, irreducible as ir, obstruction as o, teaching as t, wheels
from .domain import seed

RUNGS = tuple(range(1, 8))
STEPS = 6
LINES = 14
TEST = 12
FUEL = 4
KINDS = ("attached", "buried", "foreign")
ROUTES = ("full", "one")
STATIC_MENU = tuple(tuple(int(x == y) for x in cases.FEATURES) for y in "CDMPTH")
HAND = (t.BASE, (0,)*10)+STATIC_MENU


def join(a, b, rng, shift):
    z = wheels.splice(a, b, rng, shift) if rng.randrange(2) else wheels.splice(b, a, rng, shift)
    z.validate()
    return z


@lru_cache(128)
def chain(root, line):
    rng = Random(seed(root, "join", line))
    goals = []
    for r in RUNGS:
        x = ir.draw(seed(root, "core", r, line), 15)
        goals.append(join(x, goals[-1], rng, False) if goals else x)
    return goals


def layers(key):
    by_line = [chain(key, j) for j in range(LINES)]
    for r in range(STEPS):
        yield [o.shuffle(x[r].g, Random(seed(key, "perm", r, j))) for j, x in enumerate(by_line)]


def support(key, r, i):
    return chain(key, i)[r-1]


def grow(core, root):
    return join(core, ir.draw(seed(root, "piece"), 15), Random(root), True)


def student_goal(key, r, i):
    return grow(support(key, r, i), seed(key, "lesson", r, i))


def monitor(key, r, i):
    """No graph from the monitor is a public lesson. Make the three conditions explicit."""
    root = seed(key, "exam", r, i)
    rng = Random(root)
    source = support(key, r, i)
    held = grow(student_goal(key, r, i), seed(root, "graduate"))
    kind = KINDS[(i+r) % len(KINDS)]
    if kind == "attached":
        client = grow(source, seed(root, "neighbor"))
    elif kind == "buried":
        client = grow(grow(source, seed(root, "inner")), seed(root, "outer"))
    else:
        client = grow(support(seed(root, "stranger"), r, i), seed(root, "new"))
    return kind, o.shuffle(client.g, rng), o.shuffle(held.g, rng)


def solve(g, lib, menu, budget, key, mode, stats):
    """Charge one split for a checked reduction. Charge full cap on failure."""
    proof = fold.search(g, lib, menu, t.EXPERT, budget, key, mode == "one", stats)
    if proof is None:
        return None, budget, ()
    nodes, uses = fold.replay(g, proof, lib.facts)
    spent = (nodes-1)//2
    if nodes != 1+2*spent or spent > budget:
        raise ValueError("bad cost")
    return proof, spent, uses


def study(agenda, menus, key, mode, stop, bank=False):
    if bank and stop:
        raise ValueError("pooled discovery is static")
    library = fold.Library()
    histories, stats, records = [0], Counter(), []
    left = LINES*STEPS*FUEL
    for j, group in enumerate(agenda):
        teacher = library.prefix(histories[min(stop, j)])
        round_log = []
        for i, g in enumerate(group):
            cap = min(left, 96) if bank else FUEL
            tape = seed(key, "search", j, i)
            p, cost, used = solve(g, teacher, menus[j], cap, tape, mode, stats)
            left -= cost
            put = p is not None and library.add(fold.Fact(g, p))
            round_log.append([cost, list(used), put, fingerprint(p)])
        histories.append(len(library.facts))
        records.append(round_log)
    return library, dict(limits=histories, traces=records, stats=stats,
                         consumed=STEPS*LINES*FUEL-left)


def fingerprint(p):
    return sha256(repr(p).encode()).hexdigest()


def students(key, teacher, menu, mode, problems):
    """Each proof is transmitted separately. The student receives no references to old facts."""
    learner, stats, actions = fold.Library(), Counter(), []
    for i, g in enumerate(problems):
        if teacher.match(g) is not None:
            raise ValueError("teaching task already in the library")
        proof, cost, deps = solve(g, teacher, menu, FUEL, seed(key, "teach", i), mode, stats)
        inflated = 0
        if proof is not None:
            flat = fold.inline(proof, teacher.facts)
            inflated, none = fold.replay(g, flat, ())
            if none or not learner.add(fold.Fact(g, flat)):
                raise ValueError("hidden dependency or duplicate")
        actions.append([cost, list(deps), inflated, fingerprint(proof)])
    return learner, dict(actions=actions, count=len(learner.facts), stats=stats)
