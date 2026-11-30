"""Pytest verification suite for Objective 2(b) and multi-involution barriers:
Theorem 2 (Exact Gauge-Orbit Dimension Barrier), Klein-4 simultaneous barrier,
and Higher-Order Automorphism Trace/Norm Obstructions vs Scalar NTRU.
"""

import pytest

from research.algebraic_lattice.gauge_barriers import (
    analyze_module_lip_trace_and_norm_obstruction,
    measure_gauge_orbit_dim,
    theoretical_gauge_barrier_table,
    verify_klein4_multi_involution_barrier,
    verify_ntru_order_r_norm_descent,
)


def test_theorem2_gauge_orbit_barrier_all_regimes() -> None:
    """Verify exact real span dimension of gauge orbit O_tau across all 18 group/field/order regimes."""
    specs = theoretical_gauge_barrier_table()
    reducing_names = []
    for idx, spec in enumerate(specs):
        emp_dim = measure_gauge_orbit_dim(spec, num_samples=350, seed=2026 + idx)
        assert emp_dim == spec.theoretical_orbit_dim, (
            f"Mismatch for {spec.name}: empirical={emp_dim}, theory={spec.theoretical_orbit_dim}"
        )
        # Check consistency of total_rank_ratio = (orbit_dim / orbit_field_dim) / rank_d
        assert spec.total_rank_ratio == (spec.theoretical_orbit_dim / (spec.orbit_field_dim * spec.rank_d)) or (
            spec.total_rank_ratio.p * spec.orbit_field_dim * spec.rank_d
            == spec.total_rank_ratio.q * spec.theoretical_orbit_dim
        )
        if spec.total_rank_ratio < 1:
            reducing_names.append(spec.name)

    # Exactly 3 regimes out of 18 achieve strict linear dimension reduction (< d*n)!
    assert len(reducing_names) == 3
    assert any("HAWK" in s for s in reducing_names)
    assert any("Prime" in s for s in reducing_names)
    assert any("Totally Real" in s for s in reducing_names)


def test_klein4_multi_involution_and_order3_linearization_barriers() -> None:
    """Verify no simultaneous Klein-4 linear combination or order-3 quadratic linearization
    beats the single-involution dimension barrier."""
    res = verify_klein4_multi_involution_barrier(num_samples=450, seed=42)
    # Type I (4 field dims): single involution dim = 4 (= n), joint = 8 (= 2n), sum = 6 > 4
    assert res["type1_tau1_dim"] == 4
    assert res["type1_tau2_dim"] == 4
    assert res["type1_joint_dim"] == 8
    assert res["type1_sum_dim"] > 4
    # Type II (8 field dims): single involution dim = 8 (= n), joint2 = 16, joint3 = 24, sum = 12 > 8
    assert res["type2_tau1_dim"] == 8
    assert res["type2_joint2_dim"] == 16
    assert res["type2_joint3_dim"] == 24
    assert res["type2_sum_dim"] > 8
    # Order-3 (6 field dims): linear dim = 12 (= 2n), quadratic linearization = 16 > 12
    assert res["ord3_linear_dim"] == 12
    assert res["ord3_quadratic_linearization_dim"] == 16


@pytest.mark.parametrize("m,tau_k", [(7, 2), (9, 4), (13, 3), (19, 7)])
def test_module_lip_order3_trace_and_norm_obstruction(m: int, tau_k: int) -> None:
    """Verify Minkowski determinant inflation det(Q_tr) >= r^2 and non-Hermitian product
    for order-3 automorphisms on rank-2 Module-LIP."""
    res = analyze_module_lip_trace_and_norm_obstruction(m, tau_k, seed=100 + m)
    assert res["order_r"] == 3
    assert res["min_det_Q_tr_embedding"] > res["minkowski_lower_bound"]
    assert res["strictly_violates_unimodularity"] is True
    assert res["Q_prod_is_hermitian"] is False


@pytest.mark.parametrize("m,tau_k,q", [(9, 4, 257), (13, 3, 257), (19, 7, 257)])
def test_scalar_ntru_order3_norm_descent_contrast(m: int, tau_k: int, q: int) -> None:
    """Positive contrast: order-3 relative norm descent holds identically for commutative NTRU."""
    res = verify_ntru_order_r_norm_descent(m, tau_k, q, seed=200 + m)
    assert res["order_r"] == 3
    assert res["subfield_ntru_identity_holds"] is True
    assert res["Nf_can_rms"] > res["f_can_rms"]
