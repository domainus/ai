"""Tests for shift-polytope LP prover, Gram-volume optimizer, Joint Partial+BD, and CRT-RSA."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
import sympy

from research.factoring.boneh_durfee import boneh_durfee_factor, generate_small_d_rsa, wiener_attack
from research.factoring.coppersmith import coppersmith_high_bits
from research.factoring.math_utils import verify_factorization
from research.factoring.polytope_discover import (
    compare_unravellings,
    crt_small_dp_factor,
    discover_crt_dp_shifts,
    exact_log2_gram_volume,
    generate_crt_rsa,
    hill_climb_general_bd,
    joint_partial_bd_factor,
    lp_max_delta,
    solve_shift_polytope_lp,
)


def test_exact_log2_gram_volume_square_and_rectangular():
    rng = random.Random(404)
    # 1. Compare giant-int square matrix against SymPy exact det
    big = 1 << 200
    sq = [
        [big * 7, big * 3, rng.randint(-1000, 1000), 11],
        [big * 2, big * 5, rng.randint(-1000, 1000), -17],
        [0, 0, big // (1 << 50), 23],
        [5, -9, 13, 19],
    ]
    vol_log2, rk = exact_log2_gram_volume(sq)
    assert rk == 4
    exact_det = abs(int(sympy.Matrix(sq).det()))
    assert abs(vol_log2 - math.log2(exact_det)) < 1e-6

    # 2. Orthogonal rectangular matrix 3 x 5: norm^2 = prod ||r_i||^2
    rect = [
        [3 << 180, 4 << 180, 0, 0, 0],
        [0, 0, 5 << 160, 12 << 160, 0],
        [0, 0, 0, 0, 1 << 140],
    ]
    r_vol, r_rk = exact_log2_gram_volume(rect)
    assert r_rk == 3
    expected_log2 = (180 + math.log2(5.0)) + (160 + math.log2(13.0)) + 140.0
    assert abs(r_vol - expected_log2) < 1e-6


def test_lp_prover_and_unravelling_comparison():
    lp_unravel_6 = lp_max_delta(6, eta=0.5, use_unravel=True)
    lp_raw_6 = lp_max_delta(6, eta=0.5, use_unravel=False)
    assert lp_unravel_6 > 0.250
    assert lp_unravel_6 < 0.295
    assert lp_unravel_6 > lp_raw_6

    rsa = generate_small_d_rsa(512, 0.255, random.Random(88))
    cmp_res = compare_unravellings(rsa["n"], rsa["e"], 0.255, m=4, eta_bound=0.5)
    assert cmp_res["triangular_unravelled"]["gram_finite_slack"] > 0.0
    assert cmp_res["nontriangular_unravelled"]["is_square"] is True
    assert cmp_res["nontriangular_raw_xy"]["is_square"] is False
    assert (
        abs(
            cmp_res["nontriangular_unravelled"]["gram_finite_slack"]
            - cmp_res["nontriangular_raw_xy"]["gram_finite_slack"]
        )
        < 1e-4
    )


def test_joint_partial_bd_cracks_double_impossible_zone():
    # 20% of p's MSBs leaked (<50% Coppersmith wall) AND delta=0.33 (>0.2929 Boneh-Durfee wall)!
    rng = random.Random(51233)
    rsa = generate_small_d_rsa(512, 0.330, rng)
    n, e, p, q = int(rsa["n"]), int(rsa["e"]), int(rsa["p"]), int(rsa["q"])
    p_bits = p.bit_length()
    unknown_p_bits = int(round(p_bits * 0.80))
    p_high = (p >> unknown_p_bits) << unknown_p_bits

    # Confirm BOTH standalone attacks fail strictly here
    assert wiener_attack(n, e)["solved"] is False
    assert coppersmith_high_bits(n, p_high, unknown_p_bits, m=3, t=3, centered=True)["solved"] is False
    assert boneh_durfee_factor(n, e, 0.330, m=4, use_hillclimb=True)["solved"] is False

    # Confirm joint generalized solver breaks the Double-Impossible Zone live!
    res = joint_partial_bd_factor(n, e, p_high, unknown_p_bits, delta_bound=0.330, m=4)
    assert res["solved"] is True
    assert res["factor"] in (p, q)
    assert verify_factorization(n, {res["factor"]: 1, n // res["factor"]: 1})


def test_crt_small_dp_breaks_512bit_crt_rsa():
    rng = random.Random(909)
    rsa = generate_crt_rsa(512, alpha=0.52, delta_dp=0.055, rng=rng)
    n, e, p, q = int(rsa["n"]), int(rsa["e"]), int(rsa["p"]), int(rsa["q"])
    assert wiener_attack(n, e)["solved"] is False

    cfg = discover_crt_dp_shifts(6, rsa["alpha"], rsa["delta_dp"], 512)
    assert cfg["finite_slack"] > 0.0

    res = crt_small_dp_factor(n, e, delta_dp_bound=0.058, m=6, s=cfg["s"], t=cfg["t"])
    assert res["solved"] is True
    assert res["factor"] in (p, q)
    assert verify_factorization(n, {res["factor"]: 1, n // res["factor"]: 1})
