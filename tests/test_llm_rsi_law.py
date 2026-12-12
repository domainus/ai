"""Independent enumeration and exact limiting cases, no training or blind inputs."""

from fractions import Fraction as F
from itertools import product
from math import prod

import pytest

from research.llm_rsi.law import ALPHA, FIXED, PERFECT, Channel, adaptive, project, step, winner


def enumerate_winners(p, n, v):
    mass = [((valid, grade), w * pr)
            for valid, w, a, c in [(1, p, v.a, v.c), (0, 1 - p, v.f, v.d)]
            for grade, pr in enumerate((1 - a, a - c, c)) if w * pr]
    good = passing = 0
    for draws in product(mass, repeat=n):
        weight = prod(w for _, w in draws)
        valid, grade = max((pair for pair, _ in draws), key=lambda pair: pair[1])
        good += weight * valid
        passing += weight * (grade > 0)
    return good, passing


@pytest.mark.parametrize("v", [FIXED, FIXED.capped(), PERFECT, Channel(1, 1, 1, 1),
                               Channel(0, 0, 0, 0), Channel(0, 0, 1, 1),
                               Channel(F(1, 2), F(1, 2), 0, 1)])
def test_full_joint_law(v):
    for p, n in product([F(0), F(1, 7), F(1, 2), F(9, 10), F(1)], range(1, 5)):
        assert winner(p, n, v) == enumerate_winners(p, n, v)


def test_no_binary_confusion_matrix_identifies_ranked_search():
    p = F(1, 2)
    good, bad = Channel(d=F(0)), FIXED
    assert good.capped() == bad.capped()
    assert winner(p, 8, good)[0] > p > winner(p, 8, bad)[0]
    for d, direction in ((F("0.12779185"), 1), (F("0.12779186"), -1)):
        assert direction * (winner(p, 8, Channel(d=d))[0] - p) > 0
    # Same single-draw law but an entire slate consists of copies of a single draw.
    assert winner(p, 1)[0] == p != winner(p, 8)[0]


def test_capping_and_stress_laws():
    for n, p, y in product((1, 2, 8, 64), (F(1, 5), F(3, 4)), (F(0), F(1, 2), F(1))):
        v = adaptive(y).capped()
        r = 1 - p * v.a - (1 - p) * v.f
        gain = p * (1 - p) * (v.a - v.f) * sum(r**i for i in range(n - 1))
        q, accept = winner(p, n, v)
        assert q == p + gain
        assert accept == 1 - r**n
        assert winner(p, n, PERFECT)[0] == 1 - (1 - p)**n
        assert 1 - project(p, q) <= (ALPHA + F(1, 2)) / F(3, 2) * (1 - p)


def test_feedback_coupling_and_limits():
    for p in map(F, ["0", "0.25", "0.5", "0.75", "1"]):
        for y in map(F, ["0", "0.5", "1"]):
            p1, q = step(p, y)
            assert p1 == (3 + 10 * q + F(13, 2) * p) / F(39, 2)
            assert adaptive(q).d == F(1, 8) + (1 - q) / 4
            assert project(p, q, alpha=1, beta=0) == q
            assert project(p, q, alpha=0, beta=0) == 1
            assert project(p, q, alpha=0, beta=0, anchor=0) == 0
    assert adaptive(F(1, 2)) == FIXED


def test_rational_certificate():
    pytest.importorskip("sympy")
    from research.llm_rsi.certificate import certificate

    proof = certificate()
    assert proof["stationary"]["critical_alpha"] == "274877906944/522651217075"
    assert proof["feedback"]["ranked_steps_to_witness"] == [6, 7]


def test_invalid_parameters():
    for n in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            winner(0.5, n)
    with pytest.raises(ValueError):
        Channel(d=F(1, 2))
    with pytest.raises(ValueError):
        project(0.5, 0.6, beta=-1)
