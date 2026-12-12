"""Exact periodic batch/verification classification, including critical equality."""

from fractions import Fraction as Q
from itertools import product
import json


def spec(widths, pressure, powers, rates):
    size = len(widths)
    if not size or not rates or not all(len(a) == size for a in (pressure, powers, *rates)):
        raise ValueError("nonempty common period required")
    if any(type(x) is not int or x < 1 for x in widths):
        raise ValueError("invalid search width")
    if any(type(x) not in (int, Q) for row in (pressure, powers, *rates) for x in row):
        raise TypeError("integer or rational inputs only")
    if min(pressure) <= 0 or min(powers) < 1:
        raise ValueError("invalid pressure or batch exponent")
    if any(min(row) < 0 or max(row) > 1 or min(row) == 0 < max(row) for row in rates):
        raise ValueError("a type must always be positive or always zero")
    tiers = sorted(set(map(tuple, rates)))
    if not max(tiers[-1]) or any(any(x >= y for x, y in zip(u, v))
                                 for u, v in zip(tiers, tiers[1:])):
        raise ValueError("require a shared ranking with at least one positive type")
    return [r for r in tiers if r[0] > 0]


def geometry(widths, pressure, powers, winner):
    """Contributions per phase. Inputs have passed spec."""
    coeff = tuple(Q(c)*sum((1-Q(p))**j for j in range(n))/len(widths)
                  for n, c, p in zip(widths, pressure, winner, strict=True))
    d = sum(x*r for x, r in zip(coeff, winner, strict=True))
    return d, coeff


def choices(d, coeff, powers, rate):
    if any(type(v) not in (int, Q) for v in (d, *coeff, *powers, *rate)):
        raise TypeError("exact comparisons required")
    if not rate[0]:
        return [((), d)]
    possible = []
    # The only candidates are strict upper sets of batch exponents.
    for k in (0, *sorted(set(powers))):
        included = tuple(i for i, value in enumerate(powers) if value > k)
        exponent = d-sum(coeff[i]*rate[i] for i in included)
        if exponent < 0:
            continue
        if all((value > exponent if i in included else value < exponent)
               for i, value in enumerate(powers)):
            possible.append((included, exponent))
    return possible


def menu(widths, pressure, powers, rates):
    """Avoid enumerating an exponential product unless the caller requests profiles."""
    for winner in spec(widths, pressure, powers, rates):
        d, coeff = geometry(widths, pressure, powers, winner)
        options = [choices(d, coeff, powers, r) for r in rates]
        if all(options):
            yield winner, d, options


def profiles(widths, pressure, powers, rates):
    for winner, _, options in menu(widths, pressure, powers, rates):
        for profile in product(*options):
            if any(not a for _, a in profile):
                yield winner, profile


def margin(widths, pressure, powers, rates, winner):
    """Strictly positive iff a lower proposed winning tier is possible."""
    tiers = spec(widths, pressure, powers, rates)
    if winner not in tiers[:-1]:
        raise ValueError("require lower positive tier")
    d, coeff = geometry(widths, pressure, powers, winner)
    return max(d-h-sum(u*s for u, s, k in zip(coeff, tiers[-1], powers) if k > h)
               for h in set(powers))


WIDTH = (8, 8)
RATES = ((Q(1, 5),)*2, (Q(1, 4),)*2)
POWERS = (1, 3)
EQUAL = (Q(7, 2),)*2


def critical():
    d, coeff = geometry(WIDTH, (1, 1), POWERS, RATES[0])
    return (Q(7, 2)*d-1)/(coeff[1]*RATES[1][1])


def certificate():
    limit = critical()
    out = {"threshold": str(limit), "settings": {}}
    for arm, pressure, powers in (("equal", EQUAL, POWERS), ("weight", (1, 6), POWERS),
                                  ("invert", (6, 1), POWERS), ("spread", EQUAL, (3, 3)),
                                  ("critical", (7-limit, limit), POWERS)):
        args = (WIDTH, pressure, powers, RATES)
        rows = list(profiles(*args))
        gap = margin(*args, RATES[0])
        if (gap > 0) != any(w == RATES[0] for w, _ in rows):
            raise ArithmeticError("winner test")
        if (gap > 0) != (arm in ("equal", "invert")):
            raise ArithmeticError("risk prediction")
        out["settings"][arm] = {
            "pressure": [str(c) for c in pressure], "powers": list(powers), "margin": str(gap),
            "outcomes": [{"winner": str(w[0]), "profile": [[list(g), str(a)] for g, a in p]}
                         for w, p in rows]}
    return out


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, indent=2))
