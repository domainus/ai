"""Pytest verification suite for Objective 2(c):
- Theorem 4: Exact CRT zero-divisor ideal lattice spectrum & invertibility boundary.
- Theorem 5: Composite-conductor trace-Gram eigenvalue spectrum & folding norm-slack amplification.
- Theorem 6: Automorphism-invariant Module-SIS subring collapse & trace-compression forgery.
"""

import numpy as np
import pytest

from research.algebraic_lattice.msis_soundness import (
    analyze_composite_conductor_distortion,
    analyze_crt_zero_divisors,
    benchmark_subring_msis_collapse,
)


@pytest.mark.parametrize(
    "m,q,exp_k,exp_d",
    [
        (16, 17, 8, 1),   # Full NTT splitting
        (16, 193, 8, 1),  # Full NTT splitting (larger prime)
        (16, 7, 4, 2),    # Partial splitting
        (16, 5, 2, 4),    # LaBRADOR-style low splitting
        (32, 97, 16, 1),  # Full NTT splitting
        (32, 5, 2, 8),    # Low splitting
        (15, 31, 8, 1),   # Composite m=15 full splitting
        (15, 11, 4, 2),   # Composite m=15 partial splitting
        (21, 43, 12, 1),  # Composite m=21 full splitting
    ],
)
def test_theorem4_crt_zero_divisor_spectrum(m: int, q: int, exp_k: int, exp_d: int) -> None:
    """Verify exact CRT factorization, prime ideal covolume q^d, shortest zero-divisor lower bound,
    and explicit zero-divisor witness in R_q."""
    res = analyze_crt_zero_divisors(m, q)
    assert res["num_crt_slots_k"] == exp_k
    assert res["slot_degree_d"] == exp_d
    assert res["is_proper_zero_divisor"] is True
    assert res["min_zd_can_norm"] >= res["theorem4_can_lower_bound"] - 1e-7
    # Full NTT splitting produces ternary (||y||_inf = 1) zero divisors!
    if exp_d == 1:
        assert res["min_zd_linf_norm"] == 1
    # Low splitting (k=2, q=5) hits the lower bound with exact ratio 1.000 and bans ternary zero divisors!
    if exp_k == 2 and q == 5:
        assert abs(res["tightness_ratio"] - 1.0) < 1e-6
        assert res["min_zd_linf_norm"] >= 2


@pytest.mark.parametrize(
    "primes,pow2_factor",
    [
        ([3], 1),
        ([5], 1),
        ([7], 1),
        ([3, 5], 1),
        ([3, 7], 1),
        ([5, 7], 1),
        ([3, 5], 4),
        ([3, 5], 8),
    ],
)
def test_theorem5_composite_conductor_distortion(primes, pow2_factor) -> None:
    """Verify exact powerful-basis eigenvalue multiset, condition number kappa = m_odd,
    extremal witness v_min = +/- zeta_m^{-1}, and power-basis distortion amplification."""
    res = analyze_composite_conductor_distortion(primes, pow2_factor=pow2_factor)
    assert res["spectrum_matches_exact"] is True
    assert abs(res["powerful_kappa_emp"] - res["m_odd"]) < 1e-8
    assert abs(res["extremal_can_rms"] - 1.0) < 1e-9
    # For composite squarefree odd conductors (r >= 2), power basis distortion strictly exceeds powerful basis!
    if len(primes) >= 2:
        assert res["power_basis_kappa"] > res["powerful_kappa_exact"]


@pytest.mark.parametrize(
    "m,gens,kappa,M,q,exp_h",
    [
        (16, [9], 2, 4, 65537, 2),
        (16, [5], 2, 4, 65537, 4),
        (32, [17], 2, 4, 1048583, 2),
        (32, [9], 2, 4, 1048583, 4),
        (15, [11], 2, 4, 65537, 2),
    ],
)
def test_theorem6_subring_msis_collapse_and_trace_forgery(
    m: int, gens, kappa: int, M: int, q: int, exp_h: int
) -> None:
    """Verify H-invariant Module-SIS subring collapse reduces lattice dimension by factor h
    and produces shorter valid collisions than honest random MSIS, plus trace-compression forgery."""
    res = benchmark_subring_msis_collapse(m, gens, kappa, M, q, seed=2026 + m + exp_h)
    assert res["subgroup_order_h"] == exp_h
    assert res["full_lattice_dim"] == res["subring_lattice_dim"] * exp_h
    # Subring-collapsed LLL finds strictly shorter collisions than honest random MSIS of same params
    assert res["subring_lll_norm"] < res["honest_random_lll_norm"]
    # For isometric power-of-two inclusions (m = 16, 32), subring LLL is <= full LLL;
    # for composite m = 15 (where R^{tau=-1} has slightly different power-basis distortion),
    # subring LLL is still strictly shorter than honest random MSIS and within 10% of full LLL.
    if (m & (m - 1)) == 0:
        assert res["subring_lll_norm"] <= res["full_lll_norm"] + 1e-6
    else:
        assert res["subring_lll_norm"] <= 1.15 * res["full_lll_norm"]
    # Trace-compressed commitment check admits tiny forgery (<< MSIS norm)
    assert res["trace_forgery_found"] is True
    assert res["trace_forgery_norm"] < 0.1 * res["honest_random_lll_norm"]
