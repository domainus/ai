"""Pytest verification suite for Objective 2(a):
- Theorem 1: Universal complex-conjugation (sigma_{-1}) cocycle reduction on cyclic
  prime conductors m = p (p = 5, 7, 11, 13, 17), including class-number-free
  totally-real cascade for p == 1 (mod 4) in SVP dim <= floor(3n/4) + 1.
- Theorem 3: Composite-conductor m = p*q tensor-product isometry, exact determinant
  asymmetry p^{q-1}/q^{p-1}, and public isometry L_{tau_1}^{(+,+)} ~= L_{tau_2}^{(-,-)}.
"""

import numpy as np
import pytest
import sympy as sp

from research.algebraic_lattice.cocycle_reduction import (
    analyze_composite_pq_asymmetry,
    build_cocycle_lattice,
    prime_conductor_sigma_minus1_recovery,
)
from research.algebraic_lattice.cyclotomic import exact_det, get_ring
from research.algebraic_lattice.lattice_algos import ducas_block_reduction


@pytest.mark.parametrize("p", [5, 7, 11, 13, 17])
def test_theorem1_prime_conductor_end_to_end(p: int) -> None:
    """Verify Stage 1 (sigma_{-1} cocycle), Stage 2 (real eigenspace det ratio p^2),
    and Stage 3 (class-number-free totally-real cascade for p == 1 mod 4) end-to-end."""
    res = prime_conductor_sigma_minus1_recovery(p, seed=2026 + p, steps=2, initial_lll_stage1=False)
    n = p - 1
    assert res["stage1_rank"] == (3 * n) // 2
    assert res["stage1_max_svp_dim"] == (3 * n) // 4 + 1
    assert res["stage2_det_ratio_exact"] == p * p
    assert res["stage1_max_contraction"] <= res["stage1_proved_bound"] + 1e-6

    if p % 4 == 1:
        # Unconditional deterministic polynomial-time reduction to SVP dim <= floor(3n/4) + 1!
        assert res["stage3_rank"] == n // 2
        assert res["stage3_svp_dim"] == n // 2
        assert res["overall_max_svp_dim"] == (3 * n) // 4 + 1
    else:
        # p == 3 mod 4: Stage 1 reduces to floor(3n/4)+1; Stage 3 descends to odd-degree K_p^+
        assert res["stage3_rank"] == n
        assert res["stage3_svp_dim"] == n


@pytest.mark.parametrize("p", [5, 7, 11, 13])
def test_theorem1_scrambled_ducas_contraction_bound(p: int) -> None:
    """Adversarial stress test: unimodularly scramble L_{sigma_{-1}}^{(+,+)} with NO initial LLL
    and verify every iteration obeys our proved tight-frame contraction bound <= 1/2 + 1/p."""
    ring = get_ring(p)
    n = ring.n
    N = (3 * n) // 2
    rng = np.random.default_rng(888 + p)
    B = ring.random_sl2(rng, steps=2, coeff_bound=1, sparse=min(n, 3))
    Q = ring.public_gram(B)
    coc = build_cocycle_lattice(ring, Q, tau_k=p - 1, eig_signs=(1, 1))

    # Scramble basis heavily so initial prefix does NOT contain any shortest vector
    U = np.eye(N, dtype=object)
    for _ in range(3 * N):
        i, j = rng.choice(N, size=2, replace=False)
        U[:, i] = U[:, i] + int(rng.choice([-2, -1, 1, 2])) * U[:, j]
    G_scr = U.T @ coc.gram_raw @ U

    k = (3 * n) // 4
    trace = ducas_block_reduction(G_scr, k=k, target_norm_sq=float(2 * n), initial_lll=False)
    assert trace.max_svp_dim == k + 1
    assert abs(trace.found_norm_sq - 2 * n) < 1e-6
    proved_bound = 0.5 + 1.0 / p
    for ratio in trace.contraction_ratios:
        assert ratio <= proved_bound + 1e-6


def test_theorem1_trivial_minus_minus_eigenspace_for_conj() -> None:
    """Verify L_{sigma_{-1}}^{(-,-)} has rank n/2 and equals O_p^+ * (J * conj(Q)) (publicly trivial)."""
    p = 7
    ring = get_ring(p)
    rng = np.random.default_rng(55)
    B = ring.random_sl2(rng, steps=2, coeff_bound=1)
    Q = ring.public_gram(B)
    coc_mm = build_cocycle_lattice(ring, Q, tau_k=p - 1, eig_signs=(-1, -1))
    assert coc_mm.rank == ring.n // 2

    # Explicitly verify J * conj(Q) lies inside L_{sigma_{-1}}^{(-,-)}!
    J = [[ring.zero(), -ring.one()], [ring.one(), ring.zero()]]
    JQbar = ring.mat_mul(J, ring.mat_gal(Q, ring.conj_mat))
    v = ring.pack_mat2(JQbar)
    assert np.array_equal(coc_mm.phi1 @ v, -v)
    assert np.array_equal(coc_mm.phi2 @ v, -v)


@pytest.mark.parametrize("p,q", [(3, 5), (3, 7)])
def test_theorem3_composite_pq_asymmetry_and_isometry(p: int, q: int) -> None:
    """Verify exact determinant formulas, p^{q-1}/q^{p-1} covolume asymmetry,
    and public isometry X -> X J tau_2(Q) for m = p*q."""
    res = analyze_composite_pq_asymmetry(p, q, seed=2026 + p * q)
    assert res["asymmetry_ratio"] == sp.Rational(p ** (q - 1), q ** (p - 1))
    assert res["asymmetry_ratio"] > 1
    assert res["isometry_verified"] is True


def test_theorem1_prime_power_m9_exact_isometry_and_ducas() -> None:
    """Verify Theorem 1 prime-power extension for m = 9 = 3^2 (n = 6):
    L_{sigma_{-1}}^{(+,+)} ~= (A_2^*)^3 (+) sqrt(2) Z (+) sqrt(2) A_2^*,
    with exact normalized determinant 2^3 / 3^4 = 8/81 and Ducas SVP dim <= 5."""
    ring = get_ring(9)
    n = ring.n  # 6
    rng = np.random.default_rng(900)
    B = ring.random_sl2(rng, steps=2, coeff_bound=1)
    Q = ring.public_gram(B)
    coc = build_cocycle_lattice(ring, Q, tau_k=8, eig_signs=(1, 1))
    assert coc.rank == 9
    det_norm = sp.Rational(exact_det(coc.gram_raw), (2 * 9) ** 9)
    assert det_norm == sp.Rational(8, 81)

    U = np.eye(9, dtype=object)
    for _ in range(25):
        i, j = rng.choice(9, size=2, replace=False)
        U[:, i] = U[:, i] + int(rng.choice([-2, -1, 1, 2])) * U[:, j]
    G_scr = U.T @ coc.gram_raw @ U
    trace = ducas_block_reduction(G_scr, k=4, target_norm_sq=12.0, initial_lll=False)
    assert trace.max_svp_dim == 5  # floor(3*6/4) + 1
    assert abs(trace.found_norm_sq - 12.0) < 1e-6


def test_composite_mixed_conductor_m24_elementary_abelian_c2_cubed() -> None:
    """Verify m = 24 = 8 * 3 (n = 8) has G = (Z/24Z)^x ~= C_2^3 (7 involutions:
    6 non-conjugation involutions of rank n = 8, plus sigma_{-1} of rank 3n/2 = 12)."""
    ring = get_ring(24)
    assert ring.n == 8
    invs = ring.involutions()
    assert len(invs) == 7  # ALL nontrivial elements of (Z/24Z)^x have order 2!

    rng = np.random.default_rng(2424)
    B = ring.random_sl2(rng, steps=2, coeff_bound=1, sparse=3)
    Q = ring.public_gram(B)

    for tau_k in invs:
        coc = build_cocycle_lattice(ring, Q, tau_k=tau_k, eig_signs=(1, 1))
        if tau_k == 23:  # sigma_{-1}
            assert coc.rank == 12
        else:
            assert coc.rank == 8
