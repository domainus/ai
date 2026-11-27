"""Unit & invariant tests for native GMP LLL and hill-climbed Boneh-Durfee."""

from __future__ import annotations

import math
import random

import pytest

from research.factoring.boneh_durfee import (
    boneh_durfee_factor,
    build_unravelled_basis,
    generate_small_d_rsa,
    hill_climb_shift_profile,
    score_shift_profile,
    wiener_attack,
)
from research.factoring.math_utils import verify_factorization
from research.factoring.native_lll import NATIVE_LLL_AVAILABLE, lll_gmp_c


def test_native_gmp_lll_available_and_accurate():
    assert NATIVE_LLL_AVAILABLE is True
    rng = random.Random(19)
    basis = [[rng.randint(-10000, 10000) for _ in range(12)] for _ in range(12)]
    red = lll_gmp_c(basis)
    assert len(red) == 12
    assert math.sqrt(sum(x * x for x in red[0])) <= math.sqrt(sum(x * x for x in basis[0]))

    # Large 1024-bit scale integer matrix
    big = 1 << 1024
    big_b = [
        [big * 5, big * 11, 0, 0, 0, 0],
        [big * 3, big * 7, 1 << 400, 0, 0, 0],
        [big, big * 2, 1 << 401, 1 << 300, 0, 0],
        [1, 2, 3, 4, 1 << 250, 0],
        [7, 5, 3, 2, 1, 1 << 220],
        [2, 3, 5, 7, 11, 13],
    ]
    red_big = lll_gmp_c(big_b)
    assert len(red_big) == 6
    assert any(red_big[0])


def test_unravelled_staircase_square_closure():
    rng = random.Random(33)
    rsa = generate_small_d_rsa(256, 0.265, rng)
    for m, profs in [(4, [[], [3], [2, 4]]), (5, [[], [3, 5], [2, 4, 5]]), (6, [[3, 5], [2, 4, 6]])]:
        for km in profs:
            b = build_unravelled_basis(rsa["n"], rsa["e"], 0.27, m=m, k_mins=km)
            assert len(b["rows"]) == b["dim"]
            assert len(b["rows"][0]) == b["dim"]


def test_wiener_boundary():
    rng = random.Random(77)
    rsa_weak = generate_small_d_rsa(512, 0.23, rng)
    w1 = wiener_attack(rsa_weak["n"], rsa_weak["e"])
    assert w1["solved"] is True
    assert w1["factor"] in (rsa_weak["p"], rsa_weak["q"])

    rsa_past = generate_small_d_rsa(512, 0.26, rng)
    w2 = wiener_attack(rsa_past["n"], rsa_past["e"])
    assert w2["solved"] is False


def test_hill_climb_beats_xonly_and_full_hm():
    for m, delta in [(5, 0.265), (6, 0.270), (8, 0.275)]:
        hc = hill_climb_shift_profile(m, delta, n_bits=512)
        best_slack = hc["best_eval"]["finite_slack"]
        assert best_slack > 0.0
        assert best_slack > hc["x_only_eval"]["finite_slack"]
        assert best_slack > hc["full_hm_eval"]["finite_slack"]
        assert hc["best_eval"]["dim"] < hc["full_hm_eval"]["dim"]
        # Sanity-check individual profile scorer
        assert score_shift_profile(m, delta, 512, hc["best_k_mins"])["finite_slack"] == pytest.approx(best_slack)


@pytest.mark.parametrize("bits,delta,m", [
    (256, 0.260, 4),
    (512, 0.262, 4),
])
def test_boneh_durfee_breaks_025_wall(bits: int, delta: float, m: int):
    rng = random.Random(1234 + bits)
    rsa = generate_small_d_rsa(bits, delta, rng)
    # Confirm Wiener strictly fails here
    assert wiener_attack(rsa["n"], rsa["e"])["solved"] is False

    res = boneh_durfee_factor(rsa["n"], rsa["e"], delta + 0.002, m=m, use_hillclimb=True)
    assert res["solved"] is True
    assert res["factor"] in (rsa["p"], rsa["q"])
    assert verify_factorization(rsa["n"], {res["factor"]: 1, rsa["n"] // res["factor"]: 1})


def test_x_only_solves_below_025_and_fails_above():
    rng = random.Random(2025)
    rsa_below = generate_small_d_rsa(256, 0.230, rng)
    res_below = boneh_durfee_factor(rsa_below["n"], rsa_below["e"], 0.232, m=4, k_mins=[])
    assert res_below["solved"] is True
    assert res_below["factor"] in (rsa_below["p"], rsa_below["q"])

    rsa_above = generate_small_d_rsa(256, 0.262, rng)
    res_above_x = boneh_durfee_factor(rsa_above["n"], rsa_above["e"], 0.264, m=4, k_mins=[])
    assert res_above_x["solved"] is False

    res_above_hc = boneh_durfee_factor(rsa_above["n"], rsa_above["e"], 0.264, m=4, use_hillclimb=True)
    assert res_above_hc["solved"] is True
    assert res_above_hc["factor"] in (rsa_above["p"], rsa_above["q"])


def test_2048bit_basis_and_1024bit_live_break():
    rng = random.Random(2048)
    rsa_2048 = generate_small_d_rsa(2048, 0.260, rng)
    basis_2048 = build_unravelled_basis(rsa_2048["n"], rsa_2048["e"], 0.262, m=4, k_mins=[3])
    assert basis_2048["dim"] == 17
    assert basis_2048["X"].bit_length() >= 530

    rsa_1024 = generate_small_d_rsa(1024, 0.260, random.Random(1024))
    assert wiener_attack(rsa_1024["n"], rsa_1024["e"])["solved"] is False
    res_1024 = boneh_durfee_factor(rsa_1024["n"], rsa_1024["e"], 0.262, m=4, use_hillclimb=True)
    assert res_1024["solved"] is True
    assert res_1024["factor"] in (rsa_1024["p"], rsa_1024["q"])
    assert verify_factorization(rsa_1024["n"], {res_1024["factor"]: 1, rsa_1024["n"] // res_1024["factor"]: 1})
