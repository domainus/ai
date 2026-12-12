"""Exact finite-population plateau witness. No neural or test input."""

from fractions import Fraction as F
from math import comb

from ..law import ALPHA, BETA, project, step


def tail_upper(m):
    """Worst one-step exit bound using an exact Binomial(m,3/10) majorant."""
    if type(m) is not int or m < 1:
        raise ValueError("positive batch size required")
    y_bar = F(161, 450)
    p_bar = 1 - ALPHA + ALPHA*y_bar
    _, q = step(p_bar, y_bar)
    if not (p_bar == F(296, 585) and q < F(3, 10) and project(p_bar, y_bar) == p_bar):
        raise ArithmeticError("invalid monotone rectangle")
    threshold = m * y_bar.numerator // y_bar.denominator
    num = sum(comb(m, k) * 3**k * 7**(m-k) for k in range(threshold + 1, m + 1))
    return F(num, 10**m)


def success_lower(m):
    """A uniform lower bound on the probability of never missing again after step one."""
    b = (1 - ALPHA) / (1 + BETA)
    c = BETA / (1 + BETA)
    # First factor >= b. The remaining infinite product is >= 1 - sum of deficits.
    return (b * (1 - (1 - b) * c / (1 - c)))**(8*m)


if __name__ == "__main__":
    for m in (64, 900, 4096):
        bound = tail_upper(m)
        print(m, "one-step upper bound", float(bound), "exit time lower bound", float(1/bound))
