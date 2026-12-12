from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import product
from random import Random

import numpy as np
import pytest
from sympy.solvers.simplex import linprog

from research.llm_rsi.phase2 import order


def independent_lp(tree, budget):
    """Variables are mass per path and matched mass per path. No prefix-value recurrence."""
    demand, comparisons = [], []

    def visit(item):
        if type(item) is int:
            demand.append(item)
            return [len(demand)-1]
        scores, sub = item
        blocks = list(map(visit, sub))
        for i, j in product(range(len(blocks)), repeat=2):
            if scores[i] > scores[j]:
                comparisons.append((blocks[i], blocks[j]))
        return sum(blocks, [])

    n = len(visit(tree))
    matrix = [[1]*n+[0]*n]
    rhs = [budget]
    for upper, lower in comparisons:
        matrix.append([int(i in lower)-int(i in upper) for i in range(n)]+[0]*n)
        rhs.append(0)
    for i in range(n):
        row = [int(i == j) for j in range(n)]
        matrix.extend(([-x for x in row]+row, [0]*n+row))
        rhs.extend((0, demand[i]))
    value, _ = linprog([0]*n+[-1]*n, matrix, rhs)
    return sum(demand)+F(value)


def test_order_budget_and_unconstrained_ties():
    tree = ((3, 2, 1), (0, 45, 20))
    assert order.capacity(*tree) == 110
    assert order.deficit(tree, 100) == 5
    assert order.deficit(((1, 1, 1), tree[1]), 100) == 0
    assert order.deficit(((1, 1, 0), (5, 0, 4)), 10) == F(3, 2)
    assert order.deficit(((2, 1), (0, 1)), 1) == F(1, 2)


def test_exact_lp_reproduces_nested_price_curves():
    rng = Random(713)
    for trial in range(48):
        def subtree(m):
            return tuple(rng.randrange(3) for _ in range(m)), tuple(rng.randrange(20) for _ in range(m))
        rows = [subtree(2), subtree(2+trial % 2), rng.randrange(20)]
        if trial % 3 == 0:
            rows = [((1, 2), tuple(rows[:2])), rows[2]]
        tree = tuple(rng.randrange(3) for _ in rows), tuple(rows)
        budget = rng.randrange(90)
        assert order.deficit(tree, budget) == independent_lp(tree, budget)
        curve = order.price_curve(tree)
        assert all(x[1] > y[1] for x, y in zip(curve, curve[1:]))
        assert all(w > 0 and 0 < p <= 1 for w, p in curve)


def test_exp_brackets_against_decimal():
    with localcontext() as ctx:
        ctx.prec = 140
        for x in [0., np.nextafter(0., 1.).item(), 2**-30, .375, 8., 39., 79.99, 80., 100.]:
            a, b = order.weights(0., -x)
            value = Decimal.from_float(-x).exp()*order.UNITS
            assert a <= value <= b and b-a <= 512
    with pytest.raises(ValueError):
        order.weights(1., 1.1)


def test_duplicate_paths_count_once_and_changing_base_rank_costs_mass():
    paths = np.asarray([[0, 1, 8, 2, 8]+[12]*10]*3, np.uint8)
    current = np.zeros((len(paths), 15, 12), np.float32)
    for j in range(5):
        current[:, j, paths[0, j]] = 40
    same = order.certify(3, paths, current, current)
    assert same["distinct"] == 1 and same["lower"] == same["upper"] == "0"
    prior = current.copy()
    prior[:, 0, 1] = 41
    effect = order.certify(3, paths, current, prior)
    assert F(49, 100) < F(effect["lower"]) <= F(effect["upper"]) <= F(1, 2)
    assert order.certify(3, paths[:0], current[:0], prior[:0])["upper"] == "0"
    prior[2, 1, 0] = -100  # This card has already been used.
    assert order.certify(3, paths, current, prior) == effect
    prior[2, 1, 1] = -100
    assert order.certify(3, paths, current, prior) is None


def test_global_duplicate_prefix_includes_wrong_and_counterfactual_paths():
    paths = np.array([[[0, 1, 8, 2, 8]+[12]*10, [0, 2, 8, 1, 9]+[12]*10]], np.uint8)
    z0, z1 = paths[:, :1], paths[:, 1:]
    scores = np.zeros((1, 1, 15, 12), np.float32)
    other = scores.copy()
    batches = [(z0, scores), (z1, other)]
    n = np.array([3])
    other[0, 0, 1, 0] = 2  # Already consumed.
    other[0, 0, 1, 9] = 3  # Stack depth one.
    other[0, 0, 2, 8] = 4  # Different prefixes.
    assert order.stable(n, batches).all()
    other[0, 0, 1, 2] = 1
    assert not order.stable(n, batches).any()
    other.fill(0)
    other[0, 0, 0, 2] = -2
    assert not order.stable(n, batches).any()
