"""Sharp overlap with all prefix-wise recalibrations of the original logit order."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import groupby

import numpy as np

from .syntax import ACTIONS, SLOTS, STEPS

UNITS = 1 << 80


def capacity(scores, costs):
    """Minimum budget to saturate all children. A tie with another child imposes no cost."""
    if not scores or len(scores) != len(costs):
        raise ValueError("child layout")
    return sum(max([c]+[other for s, other in zip(scores, costs, strict=True) if s < z])
               for z, c in zip(scores, costs, strict=True))


def hull(scores, slopes):
    """Edges of the upper hull by number of active children, including free ties."""
    stack = []
    for _, value in sorted(zip(scores, slopes, strict=True), reverse=True):
        n = 1
        while stack and stack[-1][1]*n <= value*stack[-1][0]:
            size, subtotal = stack.pop()
            n += size
            value += subtotal
        stack.append((n, value))
    return [(size, F(total, size)) for size, total in stack if total]


def join(scores, curves):
    """Positive marginal match prices, in decreasing order. Widths are integer budgets."""
    events = []
    for i, curve in enumerate(curves):
        x = 0
        for width, price in curve:
            events.append((x, i, price))
            x += width
        events.append((x, i, F(0)))
    slopes = [F(0)]*len(scores)
    widths = {}
    last = 0
    for y, changes in groupby(sorted(events), key=lambda e: e[0]):
        if y > last:
            for count, price in hull(scores, slopes):
                widths[price] = widths.get(price, 0)+count*(y-last)
        for _, i, price in changes:
            slopes[i] = price
        last = y
    cap = capacity(scores, [sum(w for w, _ in curve) for curve in curves])
    if sum(widths.values()) != cap:
        raise ArithmeticError("inconsistent order costs")
    return tuple((widths[a], a) for a in sorted(widths, reverse=True))


def price_curve(tree):
    """A leaf is its integer demand. A branch is (base scores, child trees)."""
    if isinstance(tree, int):
        return ((tree, F(1)),) if tree else ()
    scores, children = tree
    return join(scores, [price_curve(child) for child in children])


def deficit(tree, budget):
    value = F(0)
    for width, price in price_curve(tree):
        take = min(width, budget)
        value += (width-take)*price
        budget -= take
    return value


def ceil(a, b):
    return -(-a//b)


@lru_cache(maxsize=65536)
def weights(top, score):
    """Outward interval for exp(score-top), in units of 2^-80. Inputs are Python floats."""
    if top == score:
        return UNITS, UNITS
    x = F(top)-F(score)
    if x < 0:
        raise ValueError("negative gap")
    if x >= 80:
        return 0, 1
    upper = term = F(1)
    for k in range(1, 19):
        term *= -x/(256*k)
        upper += term
    lower = upper-term*x/(256*19)
    lo = (lower.numerator*UNITS)//lower.denominator
    hi = ceil(upper.numerator*UNITS, upper.denominator)
    for _ in range(8):
        lo, hi = lo*lo//UNITS, ceil(hi*hi, UNITS)
    return lo, hi


class PrefixVariation(Exception):
    """The recorded legal logits do not define one prefix policy."""


def tree(arity, paths, current, prior):
    """Propagate bracketed probability through a trie of distinct observed valid paths."""
    programs = paths.tolist()
    new, old = current.tolist(), prior.tolist()
    ops = tuple(range(SLOTS, ACTIONS))

    def visit(rows, j, free, depth, lo, hi):
        if j == 2*arity-1:
            return lo, lo, hi, lo, hi, 1
        choices = free+ops if depth >= 2 else free
        first = rows[0]
        score = tuple(old[first][j][a] for a in choices)
        logit = tuple(new[first][j][a] for a in choices)
        by_choice = {a: [] for a in choices}
        for i in rows:
            if i != first and (any(old[i][j][a] != z for a, z in zip(choices, score, strict=True))
                               or any(new[i][j][a] != z for a, z in zip(choices, logit, strict=True))):
                raise PrefixVariation
            by_choice[programs[i][j]].append(i)
        top = max(logit)
        bounds = [weights(top, z) for z in logit]
        den_lo = sum(l for l, _ in bounds)
        den_hi = sum(h for _, h in bounds)
        children = []
        for a, (l, h) in zip(choices, bounds, strict=True):
            if not by_choice[a]:
                children.append((0, 0, 0, 0, 0, 0))
                continue
            next_free = tuple(k for k in free if k != a)
            item = visit(by_choice[a], j+1, next_free, depth+(1 if a < SLOTS else -1),
                         lo*l//den_hi, min(hi, ceil(hi*h, den_lo)))
            children.append(item)
        sub, c_low, c_high, lower, upper, unique = zip(*children, strict=True)
        return ((score, sub), capacity(score, c_low), capacity(score, c_high),
                sum(lower), sum(upper), sum(unique))

    if not programs:
        return 0, 0, 0, 0, 0, 0
    return visit(list(range(len(programs))), 0, tuple(range(arity)), 0, UNITS, UNITS)


def certify(arity, paths, logits, prior):
    """The caller has verified syntax, recorded probabilities and exact labels for these paths."""
    if (paths.shape != (len(paths), STEPS) or logits.shape != (len(paths), STEPS, ACTIONS)
            or prior.shape != logits.shape or not 3 <= arity <= SLOTS
            or not np.isfinite(logits).all() or not np.isfinite(prior).all()):
        raise ValueError("path layout")
    try:
        demand, low, high, total, upper, count = tree(arity, paths, logits, prior)
    except PrefixVariation:
        return None
    lower = deficit(demand, UNITS) if low > UNITS else F(0)
    if not (0 <= total <= UNITS and lower <= total and (lower > 0) == (low > UNITS)):
        raise ArithmeticError("order certificate")
    bound = lower+upper-total if high > UNITS else F(0)
    return dict(distinct=count, cost=[low, high], mass=[total, upper],
                lower=str(lower/UNITS), upper=str(min(F(1), bound/UNITS)))


def report(arity, valid, data):
    """Conditional on saved traces, independent of any further model or executor call."""
    out = []
    for i, (n, keep) in enumerate(zip(arity, valid, strict=True)):
        subset = np.flatnonzero(keep)
        current = data["raw"][i, subset]
        base = data["prior"][i, subset] if "prior" in data else current
        item = certify(int(n), data["z"][i, subset], current, base)
        if "prior" not in data and item is not None and F(item["lower"]):
            raise ArithmeticError("a model must be compatible with its own order")
        out.append(item)
    return out


def stable(arity, batches):
    """Check legal logits on all traces, including wrong, greedy and counterfactual paths."""
    ok = np.ones(len(arity), bool)
    for i, n in enumerate(arity.tolist()):
        steps = 2*n-1
        paths = np.concatenate([z[i, :, :steps] for z, _ in batches])
        scores = np.concatenate([r[i, :, :steps] for _, r in batches])
        # Equal prefixes are contiguous after lexical sorting. Test adjacent pairs only,
        # up to and including the first disagreement in the *chosen* actions.
        perm = np.lexsort(paths.T[::-1])
        paths = paths[perm]
        scores = scores[perm]
        same = np.ones((len(paths)-1, steps), dtype=bool)
        same[:, 1:] = np.logical_and.accumulate(paths[1:, :-1] == paths[:-1, :-1], axis=1)
        different = (scores[1:] != scores[:-1]) & same[:, :, None]
        if not different.any():
            continue
        for row, j, a in zip(*np.nonzero(different), strict=True):
            prefix = paths[row, :j]
            if ((a < n and a not in prefix)
                    or (a >= SLOTS and 2*np.count_nonzero(prefix < SLOTS)-j >= 2)):
                ok[i] = False
                break
    return ok


def own(data):
    return [(data["z"], data["raw"]), (data["greedy"][:, None], data["greedy_logits"][:, None])]
