"""Rational witnesses for the clock decomposition, private weights and exam predictions."""

from fractions import Fraction as Q
from itertools import combinations, product
from math import comb

from .law import H, RULES, SIZES, distribution, moment, optimal


def embedding(a, b, m):
    """Recompute exit times by solving the second difference equation on [a,b]."""
    if not (a < b and a <= m <= b):
        raise ValueError("mean outside endpoints")
    floor = m.numerator//m.denominator
    r = m-floor
    probs = (1-r, r)
    p, t = Q(0), Q(0)
    for start, weight in zip((floor, floor+1), probs, strict=True):
        if weight:
            p += weight*Q(start-a, b-a)
            t += weight*(b-start)*(start-a)
    if p != Q(m-a, b-a) or t != (b-m)*(m-a)-r*(1-r):
        raise ArithmeticError("clock moment mismatch")
    return t


def balanced_average(b, h):
    """Every deterministic vector lies below the balanced-sign supporting plane."""
    split = b//h
    q = b%2
    # Chord from split*h to (split+1)*h at a uniform random balanced direction.
    u = optimal(b, h)
    slope = h-Q(2*h*split, b-1+q)
    signs = []
    for indices in combinations(range(b), b//2):
        signs.append(tuple(-1 if i in indices else 1 for i in range(b)))
    n = equal = fixed = 0
    for w in product(range(h+1), repeat=b):
        n += 1
        actual = Q(sum(sum(x*y for x, y in zip(w, z))**2 for z in signs), len(signs))
        ceiling = u+slope*(sum(w)-b)
        if actual > ceiling:
            raise ArithmeticError("invalid supporting plane")
        extremal = sum(w)//h in (split, split+1) and all(x in (0, h) for x in w)
        if (actual == ceiling) != extremal:
            raise ArithmeticError("unexpected equality case")
        equal += actual == ceiling
        if sum(w) == b:
            fixed = max(fixed, actual)
    if fixed != optimal(b, h, fixed_total=True):
        raise ArithmeticError("incorrect fixed-total optimum")
    return n, equal


def group_minimum(b, partition, h):
    ordered = shuffled = None
    for z in product((-1, 1), repeat=b):
        prefix = [0]
        for g in partition:
            prefix.append(prefix[-1]+g)
        penalty = sum(sum(z[i:j])**2 for i, j in zip(prefix, prefix[1:]))
        cost = sum(z)**2+(h-1)*penalty
        ordered = cost if ordered is None else min(ordered, cost)
        # Sum over sign-equivalent subsets for each block of a hidden uniform permutation.
        square = Q(0)
        for g in partition:
            mass = sum(sum(a)**2 for a in combinations(z, g))
            square += Q(mass, comb(b, g))
        score = sum(z)**2+(h-1)*square
        shuffled = score if shuffled is None else min(shuffled, score)
    if ordered != moment("slate", b, h, partition) or shuffled != moment("shuffle", b, h, partition):
        raise ArithmeticError("incorrect partition minimum")
    return 2**b


def certificate():
    clocks = vectors = contacts = orders = 0
    for a in range(-7, 8):
        for b in range(a+1, 9):
            for i in range(0, 8*b+1):
                if i >= 8*a:
                    embedding(a, b, Q(i, 8))
                    clocks += 1
    for b in range(1, 7):
        for h in range(1, 5):
            cases, tight = balanced_average(b, h)
            vectors += cases
            contacts += tight
        for cut in range(1 << (b-1)):
            stops = [0]+[i for i in range(1, b) if cut >> (i-1) & 1]+[b]
            partition = tuple(j-i for i, j in zip(stops, stops[1:]))
            orders += group_minimum(b, partition, H)
    p = {str(b): {rule: {str(x): str(y) for x, y in distribution(rule, b).items()}
                  for rule in RULES} for b in SIZES}
    moments = {str(b): {rule: str(moment(rule, b)) for rule in RULES} for b in (15, 16, 176, 184)}
    # b/2 log(65/64) > b/130 > 1 by the lower endpoint bound on the integral.
    if min(Q(b, 130) for b in (176, 184)) <= 1:
        raise ArithmeticError("log coefficient")
    return dict(clock_checks=clocks, vector_checks=vectors, tight_vectors=contacts,
                ordered_checks=orders, moments=moments, probabilities=p)


if __name__ == "__main__":
    from pathlib import Path
    from ..records import load, write
    dest = Path(__file__).with_name("certificate.json")
    record = certificate()
    if dest.exists():
        if record != load(dest):
            raise ArithmeticError("certificate mismatch")
    else:
        write(dest, record)
    print({k: v for k, v in record.items() if type(v) is int})
