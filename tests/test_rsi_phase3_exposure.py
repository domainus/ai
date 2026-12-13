from fractions import Fraction as F
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np

from research.llm_rsi.phase3 import compiler, exposure as e, identical


def test_common_order_against_permutations():
    # Only three of the nine possible eight-name purchases compete in round one.
    all_opts = compiler.menus(511)
    a, b, c = map(int, all_opts[:3])
    fields = np.zeros((4096, 2), int)
    fields[[a, b], 0] = 1
    fields[[b, c], 1] = 1
    table, second = np.zeros(4096, int), np.zeros(4096, int)
    table[7], second[b] = 511, 511
    school = SimpleNamespace(table=[table, second], values=[fields, fields])
    total = 0
    for x, y in product(permutations([a, b, c]), repeat=2):
        total += all(max(order, key=lambda k: fields[k, 0]) ==
                     max(order, key=lambda k: fields[k, 1]) for order in [x, y])
    assert identical.coincidence(school, [1, 0], [0, 1]) == F(total, 36) == F(1, 9)
    assert identical.coincidence(school, [1, 0], [2, 0]) == 1
    assert identical.coincidence(school, [1, 0], [-1, 0]) == 0


def test_grade_interval_for_all_small_purchases():
    for a, b in product(range(8), repeat=2):
        c, r = e.scale(a, b, "range")
        scores = [int((b & k) == k)-int((a & k) == k) for k in (1, 2, 3, 4, 5, 6)]
        assert all(c-r <= 2*x <= c+r for x in scores)


def test_exact_distribution_comparison():
    a, b = [1, 3, 2, 4], [1, 1, 4, 6]
    vals = np.array([[0, 0], [-1, 0], [0, 1], [1, 1]])
    target = F(2, 8)
    variances = []
    for method in ("uniform", "active", "range"):
        stats = e.law(a, b, vals, method)
        variance, choice = e.performance(stats, 4, target, 3)
        variances.append(variance)
        mass = []
        for i in range(4):
            center, width = e.scale(a[i], b[i], method)
            for grade in vals[i]:
                if width:
                    mass.extend([F(stats[0], 8)+F(stats[1]*(2*int(grade)-center), 8*width)]*width)
        values = [sum(p)/3 for p in product(mass, repeat=3)]
        assert choice == F(sum(x > 0 for x in values), len(values))
        assert variance == sum((x-target)**2 for x in values)/len(values)
        assert sum(values)/len(values) == target
    assert variances[1] <= F(3, 4)*variances[0]
    assert e.performance((0, 0, (0, 0, 0)), 12, 0, 3) == (0, 0)


def test_sharp_radius_and_pointwise_failure():
    laws = e.law([1, 2], [3, 1], np.array([[0, 1], [-1, 1]]), "range")
    assert e.performance(laws, 2, F(1, 4), 5)[0] == F(9, 80)
    # Known-zero realized losses, but range allocates to both rows.
    table = np.array([[0], [0]])
    assert e.performance(e.law([1, 2], [3, 1], table, "active"), 2, 0, 1)[0] == 0
    assert e.performance(e.law([1, 2], [3, 1], table, "range"), 2, 0, 1)[0] > 0
