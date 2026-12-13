"""Finite certificate for six calibration rounds. Only exact integer arithmetic."""

from fractions import Fraction as F
from math import factorial, isqrt

D = 2**18
UNIT = 10**10
RHO = F(707, 1000)  # Lower bound for 1/sqrt(2).
INV = F(1415, 1000)
TURN = F(12, 1000)
NOISE = F(67, 1000)
DEN = F(582, 100)


def up(x):
    return F(-(-x * UNIT // 1), UNIT)


def root_down(x):
    return F(isqrt(x * UNIT**2 // 1), UNIT)


def exp_below(x):
    return sum(F(x)**n / factorial(n) for n in range(48))


def five():
    """Worst prior success probability, including all clipping events."""
    assert exp_below(F(7, 10)) > 2 and exp_below(5) > 144
    b = F(51, 100)
    assert b**2 > F(1, 4) + F(3, 4 * (D - 1))
    assert 6 + 9 * b / (4 - 5 * b) < 10
    info = F(3200 * 72, D) + F(7, 10)
    return 5 * info / (D // 256 - 5) + info / (D // 8 - F(7, 10))


def inverse_width(steps, h, radius):
    """Length per unit output on [-radius, radius], rounded up."""
    length = F(1)
    for _ in range(steps):
        r = INV * radius + TURN
        z = root_down(1 - r**2)
        c = up(r / z)
        radius = up((DEN * c + NOISE) / h)
        assert radius < F(21, 100) and 0 < r < 1 and c * TURN < 1
        slope = RHO * (1 - TURN * c) * z**3 / DEN
        slope *= h - c * radius / root_down(1 - radius**2)
        assert slope > 0
        length = up(length / slope)
    return length


def six(steps, bins=16):
    """Worst-sign success lower bound with 12 readings per stage."""
    assert steps in (8, 10) and bins >= 1
    margin = F(1, 100) if steps == 8 else F(4, 100)
    # Mills bounds with pi > 3, and conditional sign count concentration.
    assert 1 / (exp_below(4) * root_down(48)) < F(3, 1000)
    assert 1 / (exp_below(2) * root_down(24)) < F(3, 100)
    assert 2 * D * F(7, 1000)**2 >= 18
    # Gaussian, spherical and chi-square tails.
    assert RHO**2 < F(1, 2) and INV**2 > 2
    assert NOISE**2 > F(32 * 36, D)
    assert DEN**2 > (1 + NOISE)**2 + 32 * F(102, 100)
    assert (D - 1) * TURN**2 / 2 > 18
    assert F(D, 4) * F(1, 50)**2 / F(51, 50) > 18
    assert D < 6 * 210**2
    h = 1 + 32 * (1 - 2 * margin)
    widths = sum(inverse_width(steps, h, F(i, 2 * bins)) for i in range(1, bins + 1))
    mass = 210 * widths / bins
    return 1 - 6 * (mass + (7 * steps + 1) / exp_below(18))


def certificate():
    return dict(five_upper_1e10=int(up(five()) * UNIT),
                eight_lower_1e10=six(8) * UNIT // 1,
                ten_lower_1e10=six(10) * UNIT // 1)


if __name__ == "__main__":
    print(certificate())
