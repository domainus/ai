"""All error rates at once. Coefficients indexed by copy odds and excess correct odds."""
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import comb, prod

import numpy as np

WORDS = tuple(tuple(int(i in a) for i in range(4)) for a in combinations(range(4), 2))
ROOT = ((0, 0),)*4


def add(state, j, answer):
    a, b = state[j]
    change = (a+1-answer, b+answer)
    return tuple(sorted(state[:j]+(change,)+state[j+1:]))


def mass(state, target):
    """Numerator of one ordered history. No binomial multiplicities here."""
    out = np.zeros((5, sum(map(sum, state))+1), dtype=np.int64)
    out[0, 0] = 1
    for row, bit in zip(state, target):
        m, n = row[bit], sum(row)
        shared = out.copy()
        for _ in range(m):
            out[:, 1:] += out[:, :-1]  # multiply by 1+u
        if not m or m == n:
            for _ in range(max(0, n-1)):
                v = 2*shared
                v[:, 1:] += shared[:, :-1]  # multiply by 2+u
                shared = v
            if m:
                shared[:, 1:] += shared[:, :-1]
            out[1:] += shared[:-1]  # multiply by v
    return out


@cache
def likelihood(state):
    return np.stack([mass(state, x) for x in WORDS])


def greatest(rows):
    # A coefficientwise upper bound suffices only if a single action attains it.
    best = np.maximum.reduce(rows)
    if not any(np.array_equal(best, x) for x in rows):
        raise ArithmeticError("unresolved optimum")
    return best


def farther(d, e):
    """Certify |d|>|e| in the open quadrant by the two factors of d²−e²."""
    u, v = d-e, d+e
    return (np.any(u) and np.any(v) and (
        (np.all(u >= 0) and np.all(v >= 0)) or (np.all(u <= 0) and np.all(v <= 0))))


def closest(masses, policy):
    z = np.tensordot(2*np.array(WORDS).T-1, masses, axes=1)
    if policy == "inner":
        return [j for j, d in enumerate(z) if all(
            farther(e, d) or np.array_equal(d, e) or np.array_equal(d, -e) for e in z)]
    if policy == "outer":
        return [j for j, d in enumerate(z) if not any(farther(d, e) for e in z)]
    if policy == "all":
        return range(4)
    raise ValueError(policy)


@cache
def value(state, k, policy):
    if k == 0:
        return greatest(likelihood(state))
    offers = []
    for j in closest(likelihood(state), policy):
        left, right = (add(state, j, a) for a in (0, 1))
        offers.append(value(left, k-1, policy)+value(right, k-1, policy))
    return greatest(offers)


def static(plan):
    total = 0
    for x in product(*(range(n+1) for n in plan)):
        obs = tuple(sorted((a, n-a) for a, n in zip(x, plan)))
        total += prod(comb(n, a) for a, n in zip(x, plan))*greatest(likelihood(obs))
    return total


def plans(t, slots=4):
    if slots == 1:
        yield (t,)
    else:
        for x in range(t+1):
            for rest in plans(t-x, slots-1):
                if rest[0] >= x:
                    yield (x,)+rest


def evaluate(a, error, rho):
    """Homogenize the odds polynomial. Includes the edges e=0 and rho=1."""
    t = a.shape[1]-1
    return sum(int(c)*(1-2*error)**j*error**(t-j)*rho**i*(1-rho)**(4-i)
               for (i, j), c in np.ndenumerate(a))/6


def gaps(t, e, r):
    b = e*(1-r)*(1-e)**2*(1-2*e)/3
    if t <= 4:
        return 0, 0
    if t == 5:
        return b*(2*(1-e)+r*e), 0
    if t == 6:
        return 2*b*(1-e)*(1-e+2*r*e), b*(1-e)*r*e
    raise ValueError(t)


def certify(t):
    if not 1 <= t <= 6:
        raise ValueError(t)
    opt = value(ROOT, t, "all")
    split = value(ROOT, t, "inner")
    if not np.array_equal(split, value(ROOT, t, "outer")):
        raise ArithmeticError("unresolved tie")
    menu = {plan:static(plan) for plan in plans(t)}
    fixed = greatest(list(menu.values()))
    # Both sides have bidegree at most (t,4), so this is an identity test.
    for j, i in product(range(t+1), range(5)):
        e, r = Fraction(j, 2*t), Fraction(i, 4)
        actual = tuple(evaluate(opt-x, e, r) for x in (fixed, split))
        if actual != gaps(t, e, r):
            raise ArithmeticError((t, e, r))
    return (opt, split, fixed), [p for p, x in menu.items() if np.array_equal(x, fixed)]


if __name__ == "__main__":
    for t in range(1, 7):
        values, schedules = certify(t)
        print(t, schedules, [str(evaluate(x, Fraction(1, 5), 0)) for x in values])
