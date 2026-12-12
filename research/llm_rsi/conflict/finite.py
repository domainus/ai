"""Outward bounds for six updates of the exact projected probability."""

from fractions import Fraction as Q
import json

import numpy as np
import sympy as sp

from ..cadence.finite import UNITS, transition
from .law import P, ROUTES, polynomial

GRID = 65536
BATCHES = (22, 23)


def coefficients(rate, grid):
    # Return numerator coefficients for a polynomial in j and a common denominator.
    poly = sp.Poly(rate.subs(P, P/grid), P, domain=sp.QQ)
    scale, integer = poly.clear_denoms(convert=True)
    return tuple(map(int, integer.all_coeffs())), int(scale)


def evaluate(coeff, j):
    result = 0
    for k in coeff:
        result = result*j+k
    return result


def coins(route, grid):
    f, yes, _ = polynomial(route)
    fn, fd = coefficients(f, grid)
    tn, td = coefficients(yes, grid)
    output = np.empty((4, grid+1), np.int64)
    for j in range(grid+1):
        a = evaluate(fn, j)
        u, v = evaluate(tn, j)*fd, a*td
        if not 0 < a <= fd or not 0 <= u <= v:
            raise ArithmeticError("invalid kernel")
        output[:, j] = (a*UNITS//fd, (fd-a)*UNITS//fd, u*UNITS//v, (v-u)*UNITS//v)
    return output[:2], output[2:]


def enclose(grid, pair, batch, visits=6):
    if not (type(grid) is int and 8 <= grid <= 65536 and UNITS % grid == 0
            and 1 <= visits <= 6 and 1 <= batch <= 23):
        raise ValueError("invalid grid, horizon or batch")
    if len(pair) != 2 or any(row.dtype != np.int64 or row.shape != (2, grid+1)
                             or row.min() < 0 or row.max() > UNITS
                             or row.sum(axis=0).max() > UNITS for row in pair):
        raise ValueError("invalid subprobability coins")
    x = np.arange(grid+1, dtype=np.int64)
    value = np.stack((x*(UNITS//grid), UNITS-x*(UNITS//grid),
                      UNITS*(8*x < grid), UNITS*(8*x >= grid)))
    for t in reversed(range(1, visits+1)):
        value = transition(value, t, batch, Q(1), pair)
    p, miss, low, high = map(int, value[:, grid//8])
    if p+miss > UNITS or low+high > UNITS:
        raise ArithmeticError("inverted interval")
    return {"mean": [p, UNITS-miss], "retained": [high, UNITS-low]}


def predict(grid=GRID):
    cells = {}
    for route in ROUTES:
        pair = coins(route, grid)
        for batch in BATCHES:
            cells[f"{route}_{batch}"] = enclose(grid, pair, batch)
    width = max(b-a for row in cells.values() for a, b in row.values())
    return dict(grid=grid, units=UNITS, cells=cells, max_width_units=width, precise=500*width <= UNITS)


if __name__ == "__main__":
    print(json.dumps(predict(), sort_keys=True, indent=2))
