"""Learn which splices to try from the system's own public solver contests."""

from collections import Counter
from functools import lru_cache
from random import Random

import numpy as np

from .domain import seed
from .patches import WIDTHS

STAGES = (("order", 0, 3), ("color", 3, 6), ("repair", 6, 12))
BANK = 32


@lru_cache(maxsize=16384)
def predicates(code):
    """Count features of code. No solver identity, outcome or task ID."""
    out = Counter()
    for stage, lo, hi in STAGES:
        for t in code[lo:hi]:
            if t[1] == "0":
                continue
            f = stage+"."+t[2]
            out[f] += 1
            out[f+t[0]] += 1
            if hi == 12:
                out["gate."+t[3]+t[0]] += 1
                out[f+t[3]+t[0]] += 1
    return out


def induce(records):
    """Greedy regularized regression on within-contest contrasts."""
    if not records:
        return ()
    programs = [predicates(p) for turn in records for p, _ in turn]
    names = sorted(set().union(*programs))
    if not names:
        return ()
    x = np.array([[p[k] for k in names] for p in programs], dtype=float)
    target = [score for turn in records for _, score in turn]
    y = np.asarray(target, dtype=float)
    if any(len(t) != 42 for t in records):
        raise ValueError("six seven-way contests per visit")
    # Center before division so a common score shift cannot change tie breaks.
    x = (7*x-np.repeat(x.reshape(-1, 7, len(names)).sum(1), 7, axis=0))/7
    y = (7*y-np.repeat(y.reshape(-1, 7).sum(1), 7))/7
    denom = (x*x).sum(0)+3
    program = []
    for _ in range(min(len(names), 4*len(records))):
        dot = (x*y[:, None]).sum(0)
        j = int(np.argmax(dot**2/denom))
        weight = round(float(dot[j]/denom[j]), 5)
        if not weight:
            break
        program.append((names[j], weight))
        y -= weight*x[:, j]
        denom[j] = np.inf
    return tuple(program)


def score(editor, code):
    fields = predicates(code)
    return sum(v*fields[k] for k, v in editor)


def bank(parent, donors, width, key):
    """Generate possible children without executing or scoring them on a graph."""
    rng = Random(key)
    options = []
    for i in range(BANK):
        donor = donors[i % 2]
        material = []
        for _, lo, hi in STAGES:
            material.extend(rng.sample(donor[lo:hi], hi-lo))
        slots = rng.sample(range(12), width)
        options.append(tuple(m if j in slots else p for j, (m, p) in
                             enumerate(zip(material, parent, strict=True))))
    return options


def choices(parent, donors, key, old, new):
    """Return parent plus two children per pair, and flags for informative pairs."""
    programs, contest = [parent], []
    for j, width in enumerate(WIDTHS):
        options = bank(parent, donors[2*j:2*j+2], width, seed(key, "option", j))
        a, b = (max(options, key=lambda code: score(rule, code)) for rule in (old, new))
        contest.append(a != b)
        if a == b:
            b = next((c for c in options if c != a), a)
        programs.extend((a, b))
    return programs, contest


def duel(hits, contest):
    delta = [sum((values[2*j+2]-values[2*j+1]) for j, flag in enumerate(flags) if flag)
             for values, flags in zip(hits, contest, strict=True)]
    wins, losses = sum(x > 0 for x in delta), sum(x < 0 for x in delta)
    return dict(delta=delta, wins=wins, losses=losses,
                accept=sum(delta) > 0 and wins >= 2 and wins > losses)
