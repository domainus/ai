"""Independent small probability trees and integer interval checks."""

from fractions import Fraction as F
from math import comb

import numpy as np

from research.llm_rsi.finite.bounds import SCALE, binomial_table, enclose, on_line, q_indices
from research.llm_rsi.finite.limit import success_lower, tail_upper
from research.llm_rsi.law import project, step


def tree(p, y, m, n, caps):
    if n == 0:
        return F(p > F(41, 50))
    q = step(p, y, cap=caps > 0)[1]
    return sum(comb(m, k) * q**k * (1-q)**(m-k) * tree(
        project(p, F(k, m)), F(k, m), m, n-1, caps-1) for k in range(m+1))


def test_exact_small_trees_are_enclosed():
    for m, start in [(2, F(1, 2)), (3, F(9, 10)), (4, F(4, 5))]:
        bounds = enclose(m, grid=128, bits=8, horizon=3,
                         prefixes=(0, 1, 2, 3), initial=(start, start))
        for n, (lo, hi) in bounds["intervals"].items():
            prob = tree(start, on_line(start), m, 3, n)
            assert lo <= prob * SCALE <= hi


def test_rounded_law_matches_fraction():
    for m in [1, 3, 8, 64]:
        for i in range(18):
            for j in (0, 1, m//2, m):
                values = q_indices(i, j, 17, m, 16384)
                for cap in [False, True]:
                    raw = step(F(i, 17), F(j, m), cap=cap)[1] * 16384
                    assert tuple(values[2*cap:2*cap+2]) == (raw // 1, -(-raw // 1))


def test_pmf_lower_rounding():
    for m in [1, 3, 8]:
        table = binomial_table(m, 5)
        assert table.dtype == np.int64
        for i in range(33):
            for j in range(m+1):
                exact = F(comb(m, j)*i**j*(32-i)**(m-j), 32**m)
                assert table[i, j] == exact * SCALE // 1


def test_plateau_and_escape():
    assert success_lower(3) == F(15, 169)**24
    assert tail_upper(900) < F("0.000084871")
    assert 1/tail_upper(900) > 11782
    assert 1/tail_upper(4096) > 99 * 10**13


def test_independent_grade_maximum_formula():
    from research.llm_rsi.finite.simulation import selected, simulate
    p = np.array([0., .1, .322, .5, .82, .999, 1.])
    for y in [0., .5, .98, 1.]:
        for cap in (True, False):
            expected = [step(float(x), y, cap=cap)[1] for x in p]
            np.testing.assert_allclose(selected(p, y, cap), expected, atol=3e-15, rtol=0.)
    assert np.array_equal(simulate(64, 3, 100)[0], simulate(64, 3, 100)[0])


def test_integer_kernel_rejects_fixed_width_overflow_and_inexact_inputs():
    import pytest
    with pytest.raises(TypeError):
        enclose(3, np.int64(128), 8, 3, (0, 1, 2, 3))
    with pytest.raises(ValueError):
        enclose(3, 128, 8, 3, (0, 1, 2, 3), (.32, .33))


def test_interventions_do_not_reset_model_or_judge(tmp_path):
    from research.llm_rsi.finite.design import mode, next_rule
    from research.llm_rsi.finite.train import train_seed
    from research.llm_rsi.records import load

    assert next_rule("drift2", 1) == "cap"
    assert next_rule("drift2", 2) == "rank"
    assert next_rule("drift10", 10) == "cap"
    assert mode("frozen_drift3", 3) == "frozen_drift_cap"
    assert mode("frozen_drift3", 4) == "frozen_drift_rank"
    train_seed(tmp_path, 888, arms=("drift2", "drift3"), generations=3)
    hashes = load(tmp_path/"manifest_888.json")
    for g in [1, 2]:
        assert hashes[f"drift2/model_{g}.npz"] == hashes[f"drift3/model_{g}.npz"]
    assert hashes["drift2/model_3.npz"] != hashes["drift3/model_3.npz"]
    a = load(tmp_path/"888/drift2/train_2.json")
    b = load(tmp_path/"888/drift2/train_3.json")
    c = load(tmp_path/"888/drift3/train_3.json")
    assert b["d"] == c["d"] == float(F(3, 8) - F(a["selected_valid"], 3600))
    assert b["cost"] == c["cost"]
