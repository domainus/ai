"""A student builds a proof solver from anonymous one-step experiments."""
from random import Random

import numpy as np

from . import cases, implication, irreducible as ir, responses, teaching as t
from .domain import seed
from .pilot import digest

START = ("-9AX", "-1AV", "-4SK", "-4SV")
COURSE = (3, 4, 5, 6)*3
PREFIX = (t.BASE, (0,)*len(t.BASE))
SLOTS = 6
BATCHES = 2
COUNT = BATCHES*t.Tactics.batch*2


def offers(traces, key):
    """A tactic and its reversal. Shuffle before observations, independent of results."""
    pool = []
    for draw in traces:
        for v in t.roster(draw)[2:]:
            pool.extend((v, tuple(-a for a in v)))
    if len(pool) != COUNT:
        raise ValueError("tactic count")
    Random(seed(key, "order")).shuffle(pool)
    return tuple(pool)


def build(pool, chosen):
    if (len(pool) != COUNT or len(set(chosen)) != SLOTS or len(chosen) != SLOTS
            or any(type(i) is not int or not 0 <= i < COUNT for i in chosen)):
        raise ValueError("distinct tactic slots")
    return PREFIX+tuple(pool[i] for i in sorted(chosen))


def inspect_graph(graph, k, pool):
    problem = cases.Problem(graph)
    log = []
    for j in range(0, COUNT, cases.WIDTH):
        proof, _, tape = responses.run(problem, pool[j:j+cases.WIDTH], START, 1, seed(k, j))
        if proof is not None:
            implication.verify(graph, proof, 1, "agree")
        if not tape:
            raise ValueError("already closed exercise")
        log.extend(np.frombuffer(tape, dtype=np.int32).reshape(cases.WIDTH, 2).tolist())
    return log


def lesson(arg):
    k, size, pool = arg
    graph = ir.assemble(k, [15]*size)
    return digest(graph), inspect_graph(graph, k, pool)


def exercise(pool, key, workers):
    work = [(seed("exercise", key, i), size, pool) for i, size in enumerate(COURSE)]
    hashes, log = zip(*workers.map(lesson, work), strict=True)
    return dict(graphs=hashes, observations=log)


def deck(observations):
    """Rows of (probe, evidence mask). Expose no tactic or graph identities."""
    data = np.asarray(observations)
    if data.ndim != 3 or data.shape[1:] != (COUNT, 2) or not len(data) or data.dtype.kind not in "iu":
        raise ValueError("table shape")
    moves, codes = data.transpose(2, 0, 1)
    a, b = divmod(moves, cases.LIMIT)
    if (a >= b).any() or (b >= cases.LIMIT).any() or (moves < 0).any():
        raise ValueError("bad probe")
    bits = {c: (codes & (1 << i)) != 0 for i, c in enumerate(responses.EVENT)}
    if ((codes >= 128).any() or (codes < 1).any() or not bits["A"].all()
            or (bits["P"] == bits["F"]).any() or (bits["C"] & ~bits["P"]).any()
            or not np.array_equal(bits["S"], bits["P"] & ~bits["C"])
            or (bits["N"] & bits["B"]).any()):
        raise ValueError("bad evidence mask")
    return a, b, bits


def choose(observations, rule):
    """Greedy coverage by graph, probe, or endpoint. Count every occurrence for raw totals."""
    a, b, flags = deck(observations)
    chosen = []
    for _ in range(SLOTS):
        x, y = a[:, chosen, None], b[:, chosen, None]
        same = (x == a[:, None, :]) & (y == b[:, None, :])
        left = (x == a[:, None, :]) | (y == a[:, None, :])
        right = (x == b[:, None, :]) | (y == b[:, None, :])
        scores = np.zeros(COUNT, dtype=int)
        for event, unit, weight in rule:
            hit = flags[event]
            prior = hit[:, chosen, None]
            if unit == "total":
                gain = hit
            elif unit == "graph":
                gain = hit & ~prior.any(axis=1)
            elif unit == "pair":
                gain = hit & ~(prior & same).any(axis=1)
            elif unit == "vertex":
                gain = (hit & ~(prior & left).any(axis=1)).astype(int)
                gain += hit & ~(prior & right).any(axis=1)
            else:
                raise ValueError("coverage unit")
            scores += weight*gain.sum(axis=0)
        chosen.append(max((j for j in range(COUNT) if j not in chosen), key=scores.__getitem__))
    return tuple(sorted(chosen))


def simple(event, unit):
    return ((event, unit, 1),)


RULES = {"first": (), **{event+"-"+unit: simple(event, unit)
         for event in ("P", "S", "B", "A") for unit in ("total", "graph", "pair", "vertex")
         if event != "A" or unit in ("pair", "vertex")}}
