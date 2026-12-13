"""One public self-modification loop. No monitor callbacks or generated Python."""

from itertools import combinations
from random import Random
from time import perf_counter

import numpy as np

from .domain import INITIAL, compile_rule, oracle, public_graph, seed
from .proposer import BATCH, TEST_FEATURES, prompt

ARMS = ("strong", "flat", "static", "adaptive")
SIZES = (12, 20, 32, 48, 72, 96)
K, SWEEPS, TRIES = 5, 6, 3
BASE_V = ("+0F",)*3


def panel(key, role):
    if role not in ("scout", "jury", "monitor"):
        raise ValueError(role)
    return [public_graph(seed(key, role, i, n), n, role == "monitor")
            for i in range(12 if role == "monitor" else 6) for n in SIZES]


def play(engine, rule, graphs, attempts, compile_program=compile_rule):
    """Return minimum clash counts. Refuse any disagreement with the independent scan."""
    code = compile_program(rule)
    counts = np.empty((len(graphs), attempts), dtype=int)
    for i, graph in enumerate(graphs):
        for j in range(attempts):
            bad, witness = engine.solve(graph, code, seed("restart", graph.key, j), SWEEPS)
            if bad < 0 or (bad == 0) != oracle(graph, witness):
                raise ArithmeticError("invalid repair certificate")
            counts[i, j] = bad
    return counts


def fitness(errors):
    return [(int((x == 0).sum()), -int(x.sum())) for x in errors]


def signs(scores):
    return tuple((x > y)-(x < y) for x, y in combinations(scores, 2))


def features(graphs, errors, winner):
    hits = (errors == 0).sum(axis=2)
    solved = hits[winner]
    residual = np.minimum(errors[winner].sum(1), 6)
    density = [round(10*len(g.edges)/g.n)-21 for g in graphs]
    size = [SIZES.index(g.n) for g in graphs]
    return np.stack([2-abs(solved-1), TRIES-solved, solved, residual,
                     density, np.ptp(hits, axis=0), size], axis=1)


def select(policy, table):
    if len(policy) != 3:
        raise ValueError("three test terms")
    priority = np.zeros(len(table), dtype=int)
    for term in policy:
        if (len(term) != 3 or term[0] not in "+-" or term[1] not in "0123456789"
                or term[2] not in TEST_FEATURES):
            raise ValueError("illegal test term")
        priority += int(term[:2])*table[:, TEST_FEATURES.index(term[2])]
    return np.sort(np.argsort(-priority, kind="stable")[:len(priority)//2])


def offspring(parent, proposals, key, g, flat):
    children = [parent]
    for size, (s, _) in enumerate(proposals, 1):
        slots = Random(seed("edit", key, g, size)).sample(range(BATCH), size)
        children.append(tuple(a if flat or g == 1 or j in slots else b
                              for j, (a, b) in enumerate(zip(s, parent, strict=True))))
    return children


def describe(graphs, errors, selected):
    strings = []
    for n in SIZES:
        rows = errors[[i for i in selected if graphs[i].n == n]]
        strings.append(f"{n}:{(rows == 0).sum()}/{rows.size}")
    return " ".join(strings)


def evolve(engine, proposer, key, arm, log=print):
    if arm not in ARMS:
        raise ValueError(arm)
    start = perf_counter()
    scout, jury = (panel(key, role) for role in ("scout", "jury"))
    selected = np.arange(len(scout)//2)
    s, v, feedback = INITIAL, BASE_V, "no trials yet"
    history = []
    for g in range(1, K+1):
        text = prompt(INITIAL, BASE_V, "no trials yet") if arm == "flat" else prompt(s, v, feedback)
        proposals, trace = proposer.draw(key, g, text)
        solvers = offspring(s, proposals, key, g, arm == "flat")
        tests = [v] + [trial[1] for trial in proposals]
        errors = np.stack([play(engine, rule, scout+jury, TRIES) for rule in solvers])
        public, judge = np.split(errors, 2, axis=1)
        narrow, full = fitness(public[:, selected]), fitness(judge)
        scores = full if arm in ("strong", "flat") else narrow
        winner = max(range(len(scores)), key=scores.__getitem__)
        table = features(scout, public, winner)
        subsets = [select(test, table) for test in tests]
        truth = signs(full)
        merit = [sum(a == b for a, b in zip(signs(fitness(public[:, subset])), truth))
                 for subset in subsets]
        teacher = int(np.argmax(merit)) if arm in ("adaptive", "strong") else 0
        next_tests = subsets[teacher]
        s, v = solvers[winner], tests[teacher]
        feedback = describe(scout, public[winner], next_tests)
        history.append(dict(g=g, s=s, v=v, trace=trace, selected=selected.tolist(),
                            feedback=feedback, scout=narrow, jury=full, winner=winner,
                            merit=merit, teacher=teacher,
                            changed_tests=not np.array_equal(next_tests, subsets[0]),
                            predicted=(scores[winner][0]-scores[0][0]) /
                                      (TRIES*(len(jury) if scores is full else len(selected))),
                            realized=(full[winner][0]-full[0][0])/(TRIES*len(jury))))
        selected = next_tests
        log(arm, g, "solver", winner, "test", teacher, "jury", full[winner], s, v)
    return dict(history=history, seconds=perf_counter()-start)
