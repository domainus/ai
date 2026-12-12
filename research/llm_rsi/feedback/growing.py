"""An increasing batch schedule can trap the process forever with high probability."""

from fractions import Fraction as F

from ..finite.limit import tail_upper


def obstruction():
    # Markov's inequality at z>1 for a Binomial(m,0.3) count, threshold 161m/450.
    z = F(1127, 867)
    base = (F(7, 10)+F(3, 10)*z)**450 / z**161
    ratio = F(464, 1000)
    if not (0 < base < 1 and base**2 < ratio**9):
        raise ArithmeticError("geometric continuation invalid")
    head = sum(tail_upper(900+100*t) for t in range(18))
    escape = head + base**6/(1-ratio)
    mean = F(296, 585) + F(289, 585)*escape
    if escape >= F(166, 10**6) or mean >= F(506065, 10**6):
        raise ArithmeticError("claimed obstruction too strong")
    return escape, mean


if __name__ == "__main__":
    print("eventual exit, upper bound on every mean", *map(float, obstruction()))
