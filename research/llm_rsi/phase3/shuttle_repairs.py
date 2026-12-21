"""Exact list guarantees for preserving a target under simultaneous vetoes."""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb, lcm
from operator import index


@dataclass(frozen=True)
class Policy:
    m: int
    k: int
    value: Q
    inclusion: tuple
    # Adverse law as a mixture of two uniform balls, or None for conditional noise.
    balls: tuple | None

    def draw(self, observation, rng):
        """Systematic sampling with the specified marginal inclusions, no repeats."""
        observation = index(observation)
        if not 0 <= observation < 1 << self.m:
            raise ValueError("expected one bit per copy")
        scale = lcm(*(q.denominator for q in self.inclusion))
        offset = rng.randrange(scale)
        start = 0
        for j, q in enumerate(self.inclusion):
            step = int(q*scale)
            end = start+comb(self.m, j)*step
            while offset < end:
                yield observation ^ unrank(self.m, j, (offset-start)//step)
                offset += scale
            start = end


def unrank(m, j, n):
    """The nth m-bit integer with j set bits, in increasing order."""
    if not 0 <= j <= m or not 0 <= n < comb(m, j):
        raise ValueError("invalid shell rank")
    mask = 0
    while j:
        m -= 1
        count = comb(m, j)
        if n >= count:
            mask |= 1 << m
            j -= 1
            n -= count
    return mask


def parameters(m, k, error):
    m, k, e = index(m), index(k), Q(error)
    if m < 1 or not 1 <= k <= 1 << m or not 0 <= e <= Q(1, 2):
        raise ValueError("expected m >= 1, 1 <= k <= 2**m and 0 <= error <= 1/2")
    return m, k, e


def marginal(m, k, error):
    """Bound each mistake probability for each fixed target tuple."""
    m, k, e = parameters(m, k, error)
    hull = []
    size = weight = 0
    for j in range(m+1):
        n = comb(m, j)
        size += n
        weight += j*n
        x, y = Q(weight, size), min(Q(1), Q(k, size))
        while len(hull) >= 2:
            a, b, _ = hull[-2]
            c, d, _ = hull[-1]
            if (y-d)*(c-a) > (d-b)*(x-c):
                break
            hull.pop()
        hull.append((x, y, j))
    for (a, b, left), (c, d, right) in zip(hull, hull[1:]):
        if m*e > c:
            continue
        mix = (m*e-a)/(c-a)
        slope = (d-b)/(c-a)
        inc = tuple(max(Q(0), b+slope*(i-a)) for i in range(m+1))
        if sum(comb(m, i)*p for i, p in enumerate(inc)) != k or inc[0] > 1:
            raise ArithmeticError("invalid supporting line")
        return Policy(m, k, b+mix*(d-b), inc, ((left, 1-mix), (right, mix)))
    raise ArithmeticError("missing hull segment")


def conditional(m, k, error):
    """The same error bound must hold after each positive-probability history."""
    m, k, e = parameters(m, k, error)
    left, success = k, Q(0)
    inc = []
    for j in range(m+1):
        n = comb(m, j)
        take = min(left, n)
        inc.append(Q(take, n))
        success += take*e**j*(1-e)**(m-j)
        left -= take
    return Policy(m, k, success, tuple(inc), None)


if __name__ == "__main__":
    for m in (4, 8, 16, 32, 64, 128):
        for k in (1, 4, 16):
            e = Q(1, m)
            print(m, k, marginal(m, k, e).value, float(conditional(m, k, e).value))
