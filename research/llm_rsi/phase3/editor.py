"""A model-written mutation operator trained on public deletion experiments."""

import ctypes as ct
from random import Random

import numpy as np

from . import domain as d, proposer as p

ORDER = "SDCUHTF"
COLOR = "KFBRSPE"
CREDIT = "AYLWFMI"
START = ("+0S",)*3 + ("+0K",)*3 + ("-4TG", "+4AA", "+4GA", "+4DS", "+4BH", "+4OA")
NEUTRAL = ("+0A",)*3
WIDTHS = (1, 2, 3, 4, 6, 12)


class Builder(d.Engine):
    source = "construct.cpp"
    words = 30


class Writer(p.Proposer):
    window = 640
    distinct = (ORDER, COLOR, d.FEATURES, CREDIT)
    grammar = ((p.SIGN, p.DIGIT, ORDER, " ")*3 + (p.SIGN, p.DIGIT, COLOR, " ")*3
               + (p.SIGN, p.DIGIT, d.FEATURES, d.GATES, " ")*6
               + ("|",) + (p.SIGN, p.DIGIT, CREDIT, " ")*3)


def brief(rule, editor, impacts):
    return f"""Improve this 3-coloring algorithm, then improve the optimizer that edits it. MAXIMIZE the score in each stage. Use signed integer coefficients. Aim to solve large sparse graphs. Preserve working parts and escape local cycles.
Order: choose the next vertex. S=distinct neighbor colors, D=degree, C=colored neighbors, U=uncolored neighbors, H=neighbors with one option, T=uncolored neighbors with a colored neighbor, F=only one color left here.
Color: among colors causing fewest clashes. K=neighbors left no choice, F=neighbors reduced to one choice, B=options blocked, R=neighbors already blocking this color, S=sharing of color at distance two via uncolored neighbors, P=population of color, E=unused color.
Repair: maximize 8*gain plus gated terms. O=one, G=gain, B=clashes before, F=clashes after, D=degree, A=age since moved, V=times moved, T=tabu return, R=reversal, W=gain on repeated conflicts, N=noise, X=new record.
Gates: A=always S=stuck P=progress M=nonpositive gain G=positive gain H=multiple clashes L=last few clashes C=recent.
Optimizer: prioritize slots for replacement. Deletion effects on scout tests: A=hit increase, Y=residual improvement, L=lost cases, W=won cases, F=hit increase on frontier cases, M=coefficient magnitude, I=repair slot. Predict which deletions will help on other graphs.
Current algorithm: {' '.join(rule)}
Current optimizer: {' '.join(editor)}
Deleting each slot changed hit count by: {impacts}
Write a new algorithm then optimizer. Format signed single digit and feature letter per term. In repair append gate letter. No repeated feature within a stage. Three order terms, three color terms, six repair terms, |, three optimizer terms."""


def pair(term, fields):
    if (len(term) != 3 or term[0] not in "+-" or term[1] not in "0123456789"
            or term[2] not in fields):
        raise ValueError("invalid instruction")
    return int(term[:2]), fields.index(term[2])


def compile_builder(program):
    if len(program) != len(START):
        raise ValueError("builder length")
    head = [x for j, term in enumerate(program[:6])
            for x in pair(term, ORDER if j < 3 else COLOR)]
    return (ct.c_int*Builder.words)(*head, *d.compile_rule(program[6:]))


def deletions(rule):
    return [rule[:i] + (word[0]+"0"+word[2:],) + rule[i+1:]
            for i, word in enumerate(rule)]


def effects(rule, scout):
    """Rows are deleted slots, columns are available public credit signals."""
    hit = scout == 0
    delta = hit[1:].astype(int)-hit[0]
    # Panels interleave the same six sizes in each block.
    rate = hit[0].reshape(-1, 6, scout.shape[2]).mean((0, 2))
    frontier = np.tile((rate >= .15) & (rate <= .40), len(hit[0])//6)
    return np.stack([delta.sum((1, 2)), (scout[0]-scout[1:]).sum((1, 2)),
                     (delta < 0).sum((1, 2)), (delta > 0).sum((1, 2)),
                     delta[:, frontier].sum((1, 2)), [int(t[1]) for t in rule],
                     np.arange(len(rule)) >= 6], axis=1)


def priorities(editor, table):
    if len(editor) != 3:
        raise ValueError("editor length")
    return sum(w*table[:, j] for w, j in (pair(t, CREDIT) for t in editor))


def weights(values):
    # Average ranks preserve exact ties. Best vs worst odds are at most 64.
    dif = values[:, None]-values[None, :]
    return np.exp2(3*np.sign(dif).sum(1)/(len(values)-1))


def edit(key, g, parent, proposals, values, flat=False):
    rng = Random(d.seed("edits", key, g))
    mass = weights(values)
    children, masks = [], []
    for (trial, _), n in zip(proposals, WIDTHS, strict=True):
        race = [-np.log(1-rng.random())/w for w in mass]
        slots = sorted(range(len(mass)), key=race.__getitem__)[:len(mass) if flat else n]
        masks.append(sorted(slots))
        children.append(tuple(a if j in slots else b for j, (a, b)
                              in enumerate(zip(trial, parent, strict=True))))
    return children, masks
