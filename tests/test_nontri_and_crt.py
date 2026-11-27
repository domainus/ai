"""Unit & live integration tests for Track 1 (Non-Triangular Barriers & High-Depth BD)
and Track 2 (Lazy-Ortho MGS LLL/BKZ-20 + Quotient-Ring Full-e CRT-RSA + 512b Multi-Power).
"""

from __future__ import annotations

from fractions import Fraction
import random

import sympy

from research.factoring.boneh_durfee import boneh_durfee_factor, generate_small_d_rsa
from research.factoring.math_utils import verify_factorization
from research.factoring.mv_frontiers import generate_multipower_rsa, multipower_wiener_factor
from research.factoring.native_lll import NATIVE_LLL_AVAILABLE, bkz_gmp_c, lll_gmp_c
from research.factoring.nontri_and_crt_frontiers import (
    build_crt_quotient_g2_basis,
    coppersmith_p_solo_baseline,
    crt_full_e_quotient_g2_factor,
    crt_quotient_g2_asymptotic,
    crt_quotient_g2_bound,
    generate_crt_rsa_full_e,
    standard_rsa_dual_mod_tautology_audit,
    standard_rsa_high_depth_factor,
    standard_rsa_nontri_equivalence_audit,
)
from research.factoring.unravel_solvers import crt_rsa_jm07_bound, multipower_mixed_ep_factor


def test_l2_cholesky_exact_lattice_and_speedup() -> None:
    assert NATIVE_LLL_AVAILABLE is True
    rng = random.Random(7101)
    sq_dim = 18
    sq_basis = [[rng.randint(-50, 50) for _ in range(sq_dim)] for _ in range(sq_dim)]
    det_in = abs(int(sympy.Matrix(sq_basis).det()))
    assert det_in > 0

    sq_red = lll_gmp_c(sq_basis, delta=0.99)
    det_out = abs(int(sympy.Matrix(sq_red).det()))
    assert det_out == det_in
    unimod = sympy.Matrix(sq_basis).T.LUsolve(sympy.Matrix(sq_red).T)
    assert all(val.is_Integer for val in unimod)

    # Verify >=3.5x speedup (<15s vs 51.9s baseline) on 256-bit Mixed-(e, p) dim=55
    inst = generate_multipower_rsa(bits=256, r=2, delta=0.223, seed=6001)
    res = multipower_mixed_ep_factor(inst["n"], inst["e"], delta_target=0.223, r=2, te=9, tp=4)
    assert res["solved"] is True
    assert res["dim"] == 55
    assert res["factors"] == {inst["p"]: 2, inst["q"]: 1}
    assert res["lll_ms"] < 15000.0


def test_bkz20_improves_or_matches_l2() -> None:
    assert NATIVE_LLL_AVAILABLE is True
    rng = random.Random(7102)

    dim = 28
    weights = [rng.randint(1 << 28, 1 << 32) for _ in range(dim - 1)]
    sol = [rng.choice([0, 1]) for _ in range(dim - 1)]
    target = sum(w * s for w, s in zip(weights, sol))
    basis = []
    for i, w in enumerate(weights):
        row = [0] * (dim + 1)
        row[i] = 2
        row[-1] = 100 * w
        basis.append(row)
    basis.append([1] * (dim - 1) + [1, 100 * target])

    red_lll = lll_gmp_c(basis, delta=0.99)
    red_bkz = bkz_gmp_c(basis, beta=20, max_tours=2, delta=0.99)
    assert sum(v * v for v in red_bkz[0]) <= sum(v * v for v in red_lll[0])

    sq_dim = 18
    sq_basis = [[rng.randint(-40, 40) for _ in range(sq_dim)] for _ in range(sq_dim)]
    det_in = abs(int(sympy.Matrix(sq_basis).det()))
    sq_bkz = bkz_gmp_c(sq_basis, beta=20, max_tours=2, delta=0.99)
    assert abs(int(sympy.Matrix(sq_bkz).det())) == det_in
    unimod = sympy.Matrix(sq_basis).T.LUsolve(sympy.Matrix(sq_bkz).T)
    assert all(val.is_Integer for val in unimod)


def test_standard_rsa_nontri_equivalence_theorem() -> None:
    audit = standard_rsa_nontri_equivalence_audit(m_values=(4, 5), bits=256, delta=0.265, seed=7001)
    assert audit["max_equiv_diff"] < 1e-6
    assert audit["syzygy_strictly_worse"] is True
    assert len(audit["rows"]) == 2
    for row in audit["rows"]:
        assert row["max_equiv_diff"] < 1e-6
        assert row["syzygy_worse"] is True


def test_standard_rsa_dual_mod_tautology_trap() -> None:
    audit = standard_rsa_dual_mod_tautology_audit(bits=256, delta=0.32, seed=7001, te=3, tn=2)
    assert audit["lp_predicted_delta"] > 0.35
    assert audit["short_vec_count"] >= 1
    assert audit["tautology_divisible_frac"] == 1.0
    assert audit["jacobian_rank"] <= 1
    assert audit["is_tautology_trap"] is True


def test_standard_rsa_high_depth_live_break() -> None:
    rsa = generate_small_d_rsa(512, 0.272, random.Random(7001))
    r4 = boneh_durfee_factor(rsa["n"], rsa["e"], 0.273, m=4, k_mins=[3])
    assert r4["solved"] is False

    res = standard_rsa_high_depth_factor(rsa["n"], rsa["e"], 0.273, m=8)
    assert res["solved"] is True
    assert res["factors"] == {rsa["p"]: 1, rsa["q"]: 1}
    assert verify_factorization(rsa["n"], res["factors"])


def test_crt_quotient_g2_closed_form_theorem() -> None:
    cases = [(1.0, 0.0), (1.0, 0.30), (1.0, 0.40), (0.75, 0.0)]
    for alpha, beta_p in cases:
        asym = crt_quotient_g2_asymptotic(alpha, beta_p)
        expected = max(0.0, (5.0 - 4.0 * alpha + 2.0 * beta_p) / 14.0)
        assert abs(asym - expected) < 1e-12

        vals = []
        for m in (2, 3, 5, 10):
            b = crt_quotient_g2_bound(m, alpha=alpha, beta_p=beta_p)
            assert b["dim"] == (m + 1) ** 3
            vals.append(b["delta_max"])
        assert vals == sorted(vals)
        assert vals[-1] < asym

    # At zero leakage (alpha=1.0, beta_p=0.0), m=5 (dim=216) beats JM07 m=3 (dim=484)
    q_m5 = crt_quotient_g2_bound(5, alpha=1.0, beta_p=0.0)
    jm3 = crt_rsa_jm07_bound(3, 3, alpha=1.0)
    assert q_m5["dim"] == 216 < jm3["dim"] == 484
    assert q_m5["delta_max"] > jm3["delta_max"]


def test_crt_full_e_live_512bit_dim27() -> None:
    inst = generate_crt_rsa_full_e(bits=512, delta=0.020, beta_p=0.40, seed=7001)
    assert inst["alpha_actual"] >= 0.98
    solo = coppersmith_p_solo_baseline(inst["n"], inst["p_high"], inst["u_bits"])
    assert solo["solved"] is False

    res = crt_full_e_quotient_g2_factor(
        inst["n"], inst["e"], inst["p_high"], inst["u_bits"], 0.020, m=2
    )
    assert res["solved"] is True
    assert res["dim"] == 27
    assert res["factors"] == {inst["p"]: 1, inst["q"]: 1}
    assert verify_factorization(inst["n"], res["factors"])


def test_crt_full_e_live_512bit_dim64_beta30() -> None:
    inst = generate_crt_rsa_full_e(bits=512, delta=0.025, beta_p=0.30, seed=7001)
    assert inst["alpha_actual"] >= 0.98
    solo = coppersmith_p_solo_baseline(inst["n"], inst["p_high"], inst["u_bits"])
    assert solo["solved"] is False

    res = crt_full_e_quotient_g2_factor(
        inst["n"], inst["e"], inst["p_high"], inst["u_bits"], 0.025, m=3
    )
    assert res["solved"] is True
    assert res["dim"] == 64
    assert res["factors"] == {inst["p"]: 1, inst["q"]: 1}
    assert verify_factorization(inst["n"], res["factors"])


def test_multipower_512bit_mixed_ep_above_may_wall() -> None:
    inst = generate_multipower_rsa(bits=512, r=2, delta=0.224, seed=7001)
    assert inst["delta_actual"] > 2.0 / 9.0
    wiener = multipower_wiener_factor(inst["n"], inst["e"], r=2)
    assert wiener["solved"] is False

    res = multipower_mixed_ep_factor(
        inst["n"], inst["e"], delta_target=0.224, r=2, te=9, tp=4
    )
    assert res["solved"] is True
    assert res["dim"] == 55
    assert res["factors"] == {inst["p"]: 2, inst["q"]: 1}
    assert verify_factorization(inst["n"], res["factors"])


def test_crt_quotient_g2_identities_and_blind_rref() -> None:
    inst = generate_crt_rsa_full_e(bits=512, delta=0.020, beta_p=0.40, seed=7001)
    n, e, p, q, dp, dq, k, l = (
        inst["n"], inst["e"], inst["p"], inst["q"], inst["dp"], inst["dq"], inst["k"], inst["l"]
    )
    p0, q0, D0, up, uq = inst["p0"], inst["q0"], inst["D0"], inst["up"], inst["uq"]

    gp_val = 1 + up + (p0 - 1) * k
    gq_val = 1 + uq + (q0 - 1) * l
    h_val = up * uq + p0 * k * uq + q0 * l * up - D0 * k * l
    g2_val = (
        1
        + up
        + uq
        + (p0 - 1) * k
        + (q0 - 1) * l
        + (n - p0 - q0 + 1) * k * l
        - l * up
        - k * uq
    )

    assert gp_val == e * dp and gp_val % e == 0
    assert gq_val == e * dq and gq_val % e == 0
    assert h_val == 0
    assert g2_val == e * e * dp * dq and g2_val % (e * e) == 0

    b = build_crt_quotient_g2_basis(n, e, inst["p_high"], inst["u_bits"], 0.020, m=2)
    assert b["dim"] == 27
    assert all(b["rows"][r][c] == 0 for r in range(27) for c in range(r + 1, 27))
    assert all(b["rows"][r][r] != 0 for r in range(27))

    res = crt_full_e_quotient_g2_factor(n, e, inst["p_high"], inst["u_bits"], 0.020, m=2)
    assert res["solved"] is True
    assert res["rref_linear_extracted"] is True
    rels = res["rref_relations"]
    assert rels is not None

    for key_name, true_val in (("k", k), ("l", l), ("kl", k * l)):
        c_up, c_uq, c_0 = (Fraction(num, den) for num, den in rels[key_name])
        residual = Fraction(true_val) + c_up * up + c_uq * uq + c_0
        assert residual == 0
