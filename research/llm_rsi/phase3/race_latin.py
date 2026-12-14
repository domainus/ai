"""Recover the value of an untested triple from a Latin experiment."""

from fractions import Fraction
from itertools import product

import numpy as np


def square(q, kind):
    if type(q) is not int or q < 2:
        raise ValueError("order")
    x, y = np.indices((q, q))
    if kind == "cyclic":
        return (x+y) % q
    if kind == "binary" and q & (q-1) == 0:
        return x ^ y
    if kind == "punctured" and q & (q+1) == 0:
        return np.where(x == y, x, (x+1) ^ (y+1)) - (x != y)
    raise ValueError("unsupported square")


def rows(table):
    q = len(table)
    if (table.shape != (q, q) or table.dtype.kind not in "iu"
            or any(not (np.sort(t) == np.arange(q)).all() for t in (table, table.T))):
        raise ValueError("not Latin")
    return np.array([(i, j, table[i, j]) for i, j in product(range(q), repeat=2)])


def cycle(table, query):
    """Signed stencil from the orbit in two rows. Flat row numbers index measurements."""
    q = len(table)
    x, y, z = query
    other, = np.flatnonzero(table[:, y] == z)
    if other == x:
        return {x*q+y: Fraction(1)}
    inverse = np.argsort(table[other])
    orbit = [y]
    while (column := int(inverse[table[x, orbit[-1]]])) != y:
        orbit.append(column)
    m = len(orbit)
    weights = {x*q+c: Fraction(1, m) for c in orbit}
    weights.update({int(other)*q+c: Fraction(-1, m) for c in orbit})
    weights[int(other)*q+y] += 1
    return weights


def map_to_all(table):
    """Least squares and cyclic telescoping, each 64 x 16 at order four."""
    seen = rows(table)
    q = len(table)
    options = np.indices((q,)*3).reshape(3, -1).T
    hits = (options[:, None] == seen).sum(2)
    least = (q*hits-2)/(q*q)
    robust = np.zeros_like(least)
    for i, query in enumerate(options):
        for j, w in cycle(table, query).items():
            robust[i, j] = w
    return least, robust


def mix(bias, sd):
    """Least-squares weight minimizing worst per-cell MSE for the order-four XOR square."""
    if not (0 <= min(bias, sd) and np.isfinite([bias, sd]).all()):
        raise ValueError("noise scales")
    return max(0., (2*sd**2-8*bias**2)/(2*sd**2+3*bias**2)) if sd else 0.


def audit(q, name):
    table = square(q, name)
    least, robust = map_to_all(table)
    seen = rows(table)
    options = np.indices((q,)*3).reshape(3, -1).T
    basis = (options.reshape(-1, 3, 1) == np.arange(q)).reshape(-1, 3*q)
    at = np.ravel_multi_index(seen.T, (q,)*3)
    result = {}
    for tag, m in (("mean", least), ("cycle", robust)):
        if not np.allclose(m @ basis[at].astype(float), basis, rtol=0., atol=2e-13):
            raise ArithmeticError("not an exact reconstruction")
        result[tag] = dict(bias=float(np.abs(m).sum(1).max()), var=float((m*m).sum(1).max()))
    return result
