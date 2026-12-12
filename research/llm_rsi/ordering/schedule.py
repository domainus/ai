"""Exact scheduling with a fixed count law and fixed per-slot marginals."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations
from math import floor


def distribution(law):
    if len(law) < 2 or any(type(q) not in (Q, int) or q < 0 for q in law) or sum(law) != 1:
        raise ValueError("expected a rational distribution on terminal counts")
    n = len(law)-1
    return n, sum(Q(i)*q for i, q in enumerate(law))/n


def clipped_paths(law):
    """Find a simultaneous optimizer for all convex prefix objectives."""
    n, w = distribution(law)
    threshold = Q(0)
    paths = [[Q(0)] for _ in law]
    for j in range(1, n+1):
        def clip(t, m):
            return max(Q(0), m-n+j, min(j, m, t))

        def mean(t):
            return sum(p*clip(t, k) for k, p in enumerate(law))

        left = threshold
        for right in (Q(floor(threshold)+1), threshold+1):
            a, b = mean(left), mean(right)
            if a <= j*w <= b:
                threshold = left if a == b else left+(right-left)*(j*w-a)/(b-a)
                break
            left = right
        else:
            raise ArithmeticError("empty prefix constraint")
        for k, seq in enumerate(paths):
            next_mass = Q(clip(threshold, k))
            if not seq[-1] <= next_mass <= seq[-1]+1:
                raise ArithmeticError("incompatible prefixes")
            seq.append(next_mass)
    return paths


def optimal(law):
    weights = defaultdict(Q)
    for prob, path in zip(law, clipped_paths(law), strict=True):
        if not prob:
            continue
        cuts = sorted({Q(0), Q(1), *(1-(x % 1) for x in path)})
        for lo, hi in zip(cuts, cuts[1:]):
            counts = [floor(x+lo) for x in path]
            word = tuple(b-a for a, b in zip(counts, counts[1:]))
            weights[word] += prob*(hi-lo)
    return dict(weights)


def symmetric_worst(law):
    n, _ = distribution(law)
    if list(law) != list(reversed(law)):
        raise ValueError("requires symmetric count law")
    weights = defaultdict(Q)
    for k, prob in enumerate(law):
        if not prob:
            continue
        for high_first in ((True, False) if 2*k == n else (2*k > n,)):
            word = (1,)*k+(0,)*(n-k)
            weights[word if high_first else word[::-1]] += Q(prob)/(2 if 2*k == n else 1)
    return dict(weights)


def verify_weights(law, weights):
    n, w = distribution(law)
    if not all(len(word) == n and set(word) <= {0, 1} and prob >= 0 for word, prob in weights.items()):
        raise ValueError("invalid words")
    for k, q in enumerate(law):
        if sum(p for word, p in weights.items() if sum(word) == k) != q:
            raise ArithmeticError("terminal count law changed")
    if any(sum(p*word[j] for word, p in weights.items()) != w for j in range(n)):
        raise ArithmeticError("position marginal changed")


def conflicting_duals():
    """Exhibit two p values with disjoint sets of worst laws for the same grades."""
    law = (0, Q(1, 2), 0, Q(1, 2), 0, 0, 0)
    examples = (
        (Q(1, 4), ("123", "123", "456", "4", "5", "6"),
         {1: 992, 3: 1000}, (-384, -184, -84, -48, -16, 0)),
        (Q(3, 4), ("123", "124", "345", "5", "6", "6"),
         {1: 2343, 3: 2483}, (-1050, -666, -410, -378, -162, 0)),
    )
    tight = []
    for p, words, constants, price in examples:
        x, y = Q(1, 4), Q(3, 8)+p/2
        selected = defaultdict(Q)
        for s in words:
            selected[tuple(int(str(i) in s) for i in range(1, 7))] += Q(1, 6)
        verify_weights(law, selected)
        equal = set()
        for k in constants:
            for positions in combinations(range(6), k):
                word = tuple(int(i in positions) for i in range(6))
                miss, total = Q(1), Q()
                for bit in word[:-1]:
                    miss *= x if bit else y
                    total += miss
                dual = constants[k]+sum(price[i] for i in positions)
                if 1024*total > dual:
                    raise ArithmeticError("invalid dual upper bound")
                if 1024*total == dual:
                    equal.add(word)
        if not selected.keys() <= equal:
            raise ArithmeticError("duality gap")
        tight.append(equal)
    common = set.intersection(*tight)
    if any(not word[2] for word in common if sum(word) == 3):
        raise ArithmeticError("slot three obstruction failed")
    return [sorted("".join(str(i+1) for i, v in enumerate(word) if v) for word in s) for s in tight]
