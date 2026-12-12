"""Perturb the all-copy spike without changing any one-vote marginal."""

from fractions import Fraction as F
from math import comb, prod

from ..admission.law import NEG, POS, SHARED, TIE, WIDTH, probability, worst_gap
from ..law import Channel


def rule(j):
    return TIE if j == 25 else int(j >= 14)


def clean(x):
    return probability(x, 25, 14, 0, TIE)


def cluster(x, size):
    # A uniformly chosen subset shares one draw. Remaining calls are independent.
    n = 25-size
    shock = sum(comb(n, j)*x**j*(1-x)**(n-j) * (x*rule(size+j)+(1-x)*rule(j))
                for j in range(n+1))
    return (1-SHARED)*clean(x)+SHARED*shock


def jitter(x, rate):
    shock = x*clean(1-rate+rate*x)+(1-x)*clean(rate*x)
    return (1-SHARED)*clean(x)+SHARED*shock


def diffuse(x, corr):
    # Pólya urn with initial total weight h. A sequence with j successes
    # has numerator (xh) rising j times and ((1-x)h) rising 25-j times.
    h = 1/corr-1
    def rising(v, m):
        return prod(v+i for i in range(m))
    return sum(comb(25, j)*rising(x*h, j)*rising((1-x)*h, 25-j)*rule(j)
               for j in range(14, 26))/rising(h, 25)


def counterexamples():
    cases = []
    for kind, param, corr in [("cluster", s, SHARED*comb(s, 2)/comb(25, 2)) for s in (25, 24, 20)] + [
            ("jitter", r, SHARED*(1-r)**2) for r in (F(1, 100), F(1, 20))] + [
            ("diffuse", r, r) for r in (F(1, 50), F(1, 20))]:
        fn = {"cluster": cluster, "jitter": jitter, "diffuse": diffuse}[kind]
        a, f = fn(POS, param), fn(NEG, param)
        gap = worst_gap(Channel(0, a, 0, f), WIDTH)
        if (gap <= F(1, 10)) != (kind == "cluster" and param == 25):
            raise ArithmeticError("wrong sensitivity prediction")
        cases.append(dict(kind=kind, parameter=str(param), corr=str(corr), fn=str(1-a), fp=str(f),
                          gap=float(gap)))
    return cases
