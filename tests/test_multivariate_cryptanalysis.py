"""Comprehensive pytest verification suite for UOV, MAYO, and SNOVA structural cryptanalysis.

Verifies:
1. Exact finite field arithmetic GF(p^e) (char 2 & odd char), embeddings, and exact RREF/rank/nullspace.
2. Exact synthetic UOV, MAYO (whipped map), and SNOVA (F_q[S] block-ring + eigenspace splitting).
3. Ran Wedge Attack (R^{(2)}) + Merz-Ran Divided-Power (4x4 Pfaffian) exact rank & Oil recovery.
4. Furue-Ikematsu p^l-truncated rings (R^{(4)}, odd-char R^{(3)}) AND Frobenius-filtered R^{(4,2)}
   exact rank, exact column reduction over R^{(4)}, and exact Oil-subspace recovery.
5. Exact syzygy theorems:
   - Eagon-Northcott UOV degree-(v+2) syzygy count C(m, v+1) in R^{(4)},
   - Frobenius-boundary syzygy x_j^2 * P_i^2 == 0 in R^{(4,3)} (m*n extra syzygies at d=6),
   - Char-2 vs Odd-Char bipartite nilpotency theorem at bidegree (2, 2).
6. SNOVA Multi-Eigenspace Bipartite Wedge & Galois-descent FULL base-field Oil recovery on:
   - Non-symmetric odd-characteristic SNOVA (GF(5), l=2),
   - Hardened symmetric odd-characteristic SNOVA (GF(5), l=2, diag_2forms == 0),
   - Hardened symmetric odd-characteristic SNOVA (GF(3), l=3, diag_2forms == 0),
   - Exact trivariate Hilbert series match at all multidegrees.
7. Rectangular MinRank rank-drop + live Support Minors full Oil-subspace recovery (odd char & char 2).
8. MAYO whipped-map polar-cancellation identities & key-recovery sufficiency verification.
9. NIST Round 2/3 complexity invariants & monotonic ordering (odd_ns < char2+div2 < char2_plain < odd_sym).
"""

from __future__ import annotations

import numpy as np
import pytest

from research.multivariate_cryptanalysis.finite_field import GF
from research.multivariate_cryptanalysis.schemes import (
    generate_mayo,
    generate_snova,
    generate_uov,
)
from research.multivariate_cryptanalysis.exterior_algebra import (
    build_wedge_macaulay_matrix,
    divided_power_2form,
    extract_oil_subspace_from_wedge_kernel,
    plucker_vector,
    theoretical_wedge_hilbert_series,
)
from research.multivariate_cryptanalysis.truncated_rings import (
    ambient_hilbert_series_truncated,
    build_truncated_macaulay_matrix,
    extract_oil_subspace_from_truncated_kernel,
    theoretical_truncated_hilbert_series,
)
from research.multivariate_cryptanalysis.snova_eigenspace import (
    build_snova_multieigenspace_wedge_matrix,
    extract_snova_oil_from_multieigenspace_kernel,
    theoretical_bipartite_snova_hilbert_series,
)
from research.multivariate_cryptanalysis.minrank_reconciliation import (
    solve_toy_uov_via_support_minors,
    verify_rectangular_minrank_drop,
)
from research.multivariate_cryptanalysis.mayo_whipping import (
    analyze_whipped_polar_cancellation,
)
from research.multivariate_cryptanalysis.complexity import (
    eval_snova_multieigenspace_attack,
    eval_uov_truncated_attack,
    exact_multieigenspace_snova_series_coeff,
)


# =============================================================================
# 1. Finite Field & Linear Algebra Exactness
# =============================================================================


@pytest.mark.parametrize("q", [2, 3, 4, 5, 7, 8, 9, 16, 19, 25, 27, 31, 64, 256])
def test_finite_field_axioms_and_linalg(q: int) -> None:
    F = GF(q)
    rng = np.random.default_rng(100 + q)
    for _ in range(10):
        a = int(rng.integers(1, q))
        b = int(rng.integers(0, q))
        c = int(rng.integers(0, q))
        assert F.mul(a, F.inv(a)) == 1
        assert F.add(b, F.neg(b)) == 0
        assert F.mul(a, F.add(b, c)) == F.add(F.mul(a, b), F.mul(a, c))

    A = F.random_invertible(4, rng)
    Ainv = F.inv_matrix(A)
    assert np.array_equal(F.matmul(A, Ainv), F.eye(4))
    assert F.det(A) != 0

    B = F.random_array((4, 6), rng)
    K = F.nullspace(B)
    assert F.rank(B) + K.shape[0] == 6
    if K.shape[0] > 0:
        assert np.all(F.matmul(B, K.T) == 0)


@pytest.mark.parametrize("q_sub,q_ext", [(2, 8), (4, 16), (3, 9), (3, 27), (5, 25), (16, 256)])
def test_subfield_embedding_homomorphism(q_sub: int, q_ext: int) -> None:
    Fsub, Fext = GF(q_sub), GF(q_ext)
    phi = Fext.embed_subfield(Fsub)
    rng = np.random.default_rng(q_sub * 31 + q_ext)
    assert phi[0] == 0 and phi[1] == 1
    for _ in range(25):
        x = int(rng.integers(0, q_sub))
        y = int(rng.integers(0, q_sub))
        assert phi[Fsub.add(x, y)] == Fext.add(int(phi[x]), int(phi[y]))
        assert phi[Fsub.mul(x, y)] == Fext.mul(int(phi[x]), int(phi[y]))


# =============================================================================
# 2. UOV Wedge Attack & Divided Powers
# =============================================================================


def test_uov_wedge_exact_rank_and_oil_recovery() -> None:
    uov = generate_uov(q=16, n=7, m=5, o=3, seed=42)
    F = uov.field
    th = theoretical_wedge_hilbert_series(7, 5, 3, max_deg=4, include_divided_square=False)

    for d in (2, 3, 4):
        M, cols = build_wedge_macaulay_matrix(F, 7, d, uov.B_mats)
        rk = F.rank(M)
        null = M.shape[1] - rk
        assert null == th[d]["predicted_nullity"], f"d={d}: {null} != {th[d]['predicted_nullity']}"

    M3, cols3 = build_wedge_macaulay_matrix(F, 7, 3, uov.B_mats)
    K3 = F.nullspace(M3)
    assert K3.shape[0] == 1
    # Verify unique kernel vector is proportional to exact Plucker vector of O!
    plk = plucker_vector(F, uov.O_basis)
    assert F.subspace_equal(K3, plk.reshape(1, -1))
    O_rec = extract_oil_subspace_from_wedge_kernel(F, 7, 3, K3, cols3)
    assert F.subspace_equal(O_rec, uov.O_basis)
    ok, msg = uov.verify(O_rec)
    assert ok, msg


def test_divided_power_pfaffian_eliminates_char2_degree4_syzygies() -> None:
    # For n=9, m=3, o=4 at d=4: cols = C(9,4) = 126, rows = 3*C(9,2) = 108 (unsaturated!).
    # Pure wedge loses 3 Koszul + 3 char-2 (omega_i^2 == 0) = 6 syzygies -> rk_pure = 102.
    # Adding omega_i^{(2)} (4x4 Pfaffians) restores +3 exact rank -> rk_div2 = 105!
    uov = generate_uov(q=16, n=9, m=3, o=4, seed=13)
    F = uov.field
    M_pure, _ = build_wedge_macaulay_matrix(F, 9, 4, uov.B_mats, include_divided_powers=())
    M_div2, _ = build_wedge_macaulay_matrix(F, 9, 4, uov.B_mats, include_divided_powers=(2,))
    rk_pure = F.rank(M_pure)
    rk_div2 = F.rank(M_div2)
    th_p = theoretical_wedge_hilbert_series(9, 3, 4, max_deg=4, include_divided_square=False)
    th_d = theoretical_wedge_hilbert_series(9, 3, 4, max_deg=4, include_divided_square=True)
    assert M_pure.shape[1] - rk_pure == th_p[4]["predicted_nullity"]
    assert M_div2.shape[1] - rk_div2 == th_d[4]["predicted_nullity"]
    assert rk_div2 == rk_pure + 3  # Exactly +m = +3 restored rank!


# =============================================================================
# 3. Furue-Ikematsu R^{(p^l)} AND Frobenius-Filtered R^{(4, 2)}
# =============================================================================


@pytest.mark.parametrize("n,m,o", [(5, 6, 2), (6, 8, 2), (7, 10, 2)])
def test_frobenius_filtered_R4_b2_recovers_oil_with_smaller_matrix_than_R4(n: int, m: int, o: int) -> None:
    uov = generate_uov(q=16, n=n, m=m, o=o, seed=11)
    F = uov.field

    # Pure wedge R^{(2)} at d=o=2 FAILS to recover (nullity > 1)
    M_r2, _ = build_truncated_macaulay_matrix(F, n, 2, uov.P_mats, max_exp=2, frob_weight_bound=1)
    assert M_r2.shape[1] - F.rank(M_r2) > 1

    # Frobenius-filtered R^{(4, 2)} at d=4 recovers EXACT Oil subspace with strictly fewer cols than R^{(4)}!
    M_b2, cols_b2 = build_truncated_macaulay_matrix(F, n, 4, uov.P_mats, max_exp=4, frob_weight_bound=2)
    M_r4, cols_r4 = build_truncated_macaulay_matrix(F, n, 4, uov.P_mats, max_exp=4, frob_weight_bound=None)
    assert M_b2.shape[1] < M_r4.shape[1]

    rk_b2 = F.rank(M_b2)
    assert M_b2.shape[1] - rk_b2 == o  # Exact Oil kernel dim at top degree o+2 in R^{(4,2)} is o!
    K_b2 = F.nullspace(M_b2)
    O_rec = extract_oil_subspace_from_truncated_kernel(F, n, 4, K_b2, cols_b2, max_exp=4, frob_weight_bound=2)
    assert F.subspace_equal(O_rec, uov.O_basis)
    assert uov.verify(O_rec)[0]


def test_odd_char_R3_exact_rank_and_oil_recovery() -> None:
    uov3 = generate_uov(q=3, n=5, m=4, o=2, seed=55)
    F3 = uov3.field
    th3 = theoretical_truncated_hilbert_series(5, 4, 2, p=3, ell=1, max_deg=4)
    for d in (2, 3, 4):
        M, cols = build_truncated_macaulay_matrix(F3, 5, d, uov3.P_mats, max_exp=3)
        assert M.shape[1] - F3.rank(M) == th3[d]["predicted_nullity"]

    M4, cols4 = build_truncated_macaulay_matrix(F3, 5, 4, uov3.P_mats, max_exp=3)
    K4 = F3.nullspace(M4)
    assert K4.shape[0] == 1
    O_rec = extract_oil_subspace_from_truncated_kernel(F3, 5, 4, K4, cols4, max_exp=3)
    assert F3.subspace_equal(O_rec, uov3.O_basis)
    assert uov3.verify(O_rec)[0]


def test_exact_syzygy_discoveries_eagon_northcott_and_frobenius_boundary() -> None:
    # 1. Eagon-Northcott UOV degree-(v+2) determinantal syzygy: C(m, v+1) = C(4, 4) = 1 at d=5
    uov = generate_uov(q=256, n=6, m=4, o=3, seed=0)
    F256 = uov.field
    M_uov, _ = build_truncated_macaulay_matrix(F256, 6, 5, uov.P_mats, max_exp=4)
    rng = np.random.default_rng(500)
    P_gen = [np.triu(F256.random_array((6, 6), rng)) for _ in range(4)]
    M_gen, _ = build_truncated_macaulay_matrix(F256, 6, 5, P_gen, max_exp=4)
    assert F256.rank(M_gen) - F256.rank(M_uov) == 1

    # 2. Frobenius-boundary syzygy x_j^2 * P_i^2 == 0 in R^{(4, 3)} at d=6 (m*n = 2*5 = 10 extra syzygies)
    F16 = GF(16)
    rng16 = np.random.default_rng(77)
    P_g5 = [np.triu(F16.random_array((5, 5), rng16)) for _ in range(2)]
    M_b3, _ = build_truncated_macaulay_matrix(F16, 5, 6, P_g5, max_exp=4, frob_weight_bound=3)
    assert M_b3.shape[1] - F16.rank(M_b3) == 20  # 10 (no-boundary) + 10 (m*n boundary syzygies)


# =============================================================================
# 4. SNOVA Multi-Eigenspace Bipartite Wedge (Char 2 & Odd Char, Sym & Non-Sym)
# =============================================================================


@pytest.mark.parametrize(
    "q,v,o,m,l,sym,md,seed",
    [
        (5, 3, 2, 2, 2, False, (2, 2), 19),     # Odd-char non-symmetric SNOVA l=2
        (5, 2, 3, 3, 2, True,  (3, 2), 42),     # Hardened symmetric odd-char SNOVA l=2 (unbalanced!)
        (3, 2, 2, 2, 3, True,  (2, 2, 1), 77),  # Hardened symmetric odd-char SNOVA l=3 (unbalanced!)
    ],
)
def test_snova_odd_char_full_base_field_key_recovery(
    q: int, v: int, o: int, m: int, l: int, sym: bool, md: tuple, seed: int
) -> None:
    snova = generate_snova(q=q, v=v, o=o, l=l, m=m, symmetric_F=sym, seed=seed)
    ext = snova.ext_field
    M, cols, meta = build_snova_multieigenspace_wedge_matrix(snova, md, use_diagonal_skew=True)
    if sym:
        # Must have ZERO diagonal alternating 2-forms in odd characteristic!
        assert meta["gen_counts"]["diag_2forms"] == 0
    rk = ext.rank(M)
    null = M.shape[1] - rk
    assert null == meta["expected_oil_kernel_dim"]

    K = ext.nullspace(M)
    _, O_base_rec = extract_snova_oil_from_multieigenspace_kernel(
        snova, md, K, cols, meta["decomp"], slot=0
    )
    assert snova.field.subspace_equal(O_base_rec, snova.O_basis)
    ok, msg = snova.verify(O_base_rec)
    assert ok, msg


def test_snova_char2_vs_odd_bipartite_nilpotency_theorem() -> None:
    # At md=(2, 2) with symmetric_F=True, m=3, v=3, o=2:
    # - GF(4) without 2x2 minors loses 3 ranks to eta_i^2 == 0 -> nullity 31
    # - GF(4) WITH 2x2 minors restores +3 rank -> nullity 28
    # - GF(5) odd char WITHOUT minors AUTOMATICALLY achieves nullity 28!
    s4 = generate_snova(q=4, v=3, o=2, l=2, m=3, symmetric_F=True, seed=23)
    M4_no, _, _ = build_snova_multieigenspace_wedge_matrix(s4, (2, 2), use_diagonal_skew=False, include_bipartite_minors=())
    M4_m2, _, _ = build_snova_multieigenspace_wedge_matrix(s4, (2, 2), use_diagonal_skew=False, include_bipartite_minors=(2,))
    s5 = generate_snova(q=5, v=3, o=2, l=2, m=3, symmetric_F=True, seed=23)
    M5_no, _, _ = build_snova_multieigenspace_wedge_matrix(s5, (2, 2), use_diagonal_skew=False, include_bipartite_minors=())

    assert M4_no.shape[1] - s4.ext_field.rank(M4_no) == 31
    assert M4_m2.shape[1] - s4.ext_field.rank(M4_m2) == 28
    assert M5_no.shape[1] - s5.ext_field.rank(M5_no) == 28


def test_snova_trivariate_hilbert_series_exact_match() -> None:
    s = generate_snova(q=3, v=2, o=2, l=3, m=2, symmetric_F=True, seed=77)
    for md in [(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2)]:
        M, _, _ = build_snova_multieigenspace_wedge_matrix(s, md, use_diagonal_skew=True)
        obs_null = M.shape[1] - s.ext_field.rank(M)
        th = exact_multieigenspace_snova_series_coeff((4, 4, 4), (2, 2, 2), m=2, p=3, multideg=md, symmetric_F=True)
        pred_null = max(th["raw_series_coeff"], th["oil_kernel_dim"])
        assert obs_null == pred_null


# =============================================================================
# 5. Rectangular MinRank, Support Minors & MAYO Whipping
# =============================================================================


def test_rectangular_minrank_and_live_support_minors_recovery() -> None:
    # Rectangular rank drop
    uov = generate_uov(q=16, n=8, m=3, o=3, seed=10)
    drop = verify_rectangular_minrank_drop(uov.field, uov.B_mats, uov.O_basis, k=3, seed=1)
    assert drop["observed_oil_rank"] <= drop["target_rank_v"]
    assert drop["rank_drop"] >= 1

    # Live Support Minors recovery in BOTH odd char (unique kernel) and char 2 (deg-0 Plucker projection)
    for q in (5, 16):
        uov_sm = generate_uov(q=q, n=5, m=10, o=2, seed=42)
        res = solve_toy_uov_via_support_minors(uov_sm.field, uov_sm.B_mats, o=2, b=2)
        assert res["recovered"] is True
        assert res["deg0_plucker_rank"] == 1
        assert uov_sm.field.subspace_equal(res["O_recovered"], uov_sm.O_basis)
        assert uov_sm.verify(res["O_recovered"])[0]


def test_mayo_whipped_polar_cancellation_and_key_recovery_sufficiency() -> None:
    mayo = generate_mayo(q=16, n=8, m=6, o=2, k=3, seed=5)
    audit = analyze_whipped_polar_cancellation(mayo, seed=7)
    assert audit["diag_1d_polar_cancellation_exact"] is True
    assert audit["subspace_2d_decomposition_exact"] is True
    assert audit["whipping_adds_no_new_base_polar_forms"] is True


# =============================================================================
# 6. NIST Complexity Theorem Invariants
# =============================================================================


def test_nist_complexity_invariants() -> None:
    # 1. MAYO_2 (R2) broken well below 143 bits; MAYO_two (R3) restored above wedge threshold
    m2_r2 = eval_uov_truncated_attack(81, 64, 17, 16, mode="wedge_R2", max_deg=25)
    assert m2_r2 is not None and m2_r2["log2_gates_wiedemann"] < 120.0
    m2_r3 = eval_uov_truncated_attack(86, 64, 13, 16, mode="wedge_R2", max_deg=25)
    assert m2_r3 is None

    # 2. SNOVA Odd-Characteristic Paradox on (37, 17, q, 2):
    #    Under Block-Wiedemann with optimal minimal-subset row weighting:
    #      odd_nonsym < char2+div2 < char2_plain << odd_sym_hardened!
    #    Under Strassen (omega=2.807), N_cols is identical so q=19 is +0.17b slower than q=16!
    c2_plain = eval_snova_multieigenspace_attack(37, 17, 16, 2, symmetric_F=False, include_char2_minors=False)
    c2_div2  = eval_snova_multieigenspace_attack(37, 17, 16, 2, symmetric_F=False, include_char2_minors=True)
    odd_ns   = eval_snova_multieigenspace_attack(37, 17, 19, 2, symmetric_F=False, include_char2_minors=False)
    odd_sym  = eval_snova_multieigenspace_attack(37, 17, 19, 2, symmetric_F=True,  include_char2_minors=False)
    assert all(x is not None for x in (c2_plain, c2_div2, odd_ns, odd_sym))
    assert odd_ns["log2_gates_wiedemann"] < c2_div2["log2_gates_wiedemann"] < c2_plain["log2_gates_wiedemann"]
    assert odd_ns["log2_gates_strassen"] > c2_div2["log2_gates_strassen"]
    assert odd_sym["log2_gates_wiedemann"] > 180.0


# =============================================================================
# 7. Adversarial Audit Regression Tests (C1-C4, M1-M6)
# =============================================================================


def test_audit_c1_char2_symmetric_snova_is_alternating_and_consistent() -> None:
    s = generate_snova(q=4, v=3, o=2, l=2, m=2, symmetric_F=True, seed=7)
    dec = s.eigenspace_decomposition()
    M00 = dec["P_blocks"][(0, 0, 0)]
    assert np.array_equal(M00, M00.T)
    assert np.all(np.diag(M00) == 0)
    # Must extract m = 2 diagonal alternating 2-forms on slot 0 (NOT 0!)
    M, _, meta = build_snova_multieigenspace_wedge_matrix(s, (2, 0), use_diagonal_skew=True)
    assert meta["gen_counts"]["diag_2forms"] == 2
    assert s.ext_field.rank(M) == 2


def test_audit_c3_snova_unbalanced_projection_and_polarization_lift() -> None:
    s = generate_snova(q=5, v=2, o=3, l=2, m=3, symmetric_F=False, seed=37)
    # Unbalanced projection: drop 1 coord in E_0 (o'_0=2), drop 2 coords in E_1 (o'_1=1)
    proj = {0: [0, 1, 2, 3], 1: [0, 1, 2]}
    M, cols, meta = build_snova_multieigenspace_wedge_matrix(s, (2, 1), use_diagonal_skew=True, project_coords=proj)
    assert meta["o_proj"] == [2, 1]
    assert meta["expected_oil_kernel_dim"] == 1
    rk = s.ext_field.rank(M)
    assert M.shape[1] - rk == 1
    K = s.ext_field.nullspace(M)
    O0_lifted, O_base_lifted = extract_snova_oil_from_multieigenspace_kernel(
        s, (2, 1), K, cols, meta["decomp"], slot=0, coord_sets=meta["coord_sets"]
    )
    assert O0_lifted.shape[0] == 3
    assert s.field.subspace_equal(O_base_lifted, s.O_basis)
    assert s.verify(O_base_lifted)[0]


def test_audit_target2_divided_power_hilbert_series_exact_at_degree_6() -> None:
    # Unsaturated degree-6 test: n=11, m=1, o=4 -> pure nullity=186, div2 nullity=132 (+54 rank!)
    uov = generate_uov(q=16, n=11, m=1, o=4, seed=5)
    F = uov.field
    M_p, _ = build_wedge_macaulay_matrix(F, 11, 6, uov.B_mats, include_divided_powers=())
    M_d, _ = build_wedge_macaulay_matrix(F, 11, 6, uov.B_mats, include_divided_powers=(2,))
    th_p = theoretical_wedge_hilbert_series(11, 1, 4, max_deg=6, include_divided_square=False)[6]
    th_d = theoretical_wedge_hilbert_series(11, 1, 4, max_deg=6, include_divided_square=True)[6]
    assert M_p.shape[1] - F.rank(M_p) == th_p["predicted_nullity"] == 186
    assert M_d.shape[1] - F.rank(M_d) == th_d["predicted_nullity"] == 132


def test_audit_m2_mayo_companion_matrix_is_genuinely_irreducible() -> None:
    # Every nonzero polynomial in E of degree < m must be invertible over GF(q)!
    mayo = generate_mayo(q=16, n=8, m=6, o=2, k=3, seed=5)
    F = mayo.field
    rng = np.random.default_rng(123)
    for _ in range(10):
        coeffs = F.random_array(mayo.m, rng)
        if not np.any(coeffs):
            coeffs[0] = 1
        mat = F.zeros((mayo.m, mayo.m))
        for deg, c in enumerate(coeffs):
            if int(c) != 0:
                mat = F.add_arr(mat, F.mul_scalar(mayo._E_pow(deg), int(c)))
        assert F.rank(mat) == mayo.m


def test_audit_c2_rectangular_minrank_non_null_on_nist_uov_and_mayo() -> None:
    from research.multivariate_cryptanalysis.complexity import eval_rectangular_minrank_uov
    r_uov = eval_rectangular_minrank_uov(112, 44, 44, 256, max_k=3, max_b=25)
    r_m2 = eval_rectangular_minrank_uov(81, 64, 17, 16, max_k=3, max_b=25)
    assert r_uov is not None and r_uov["log2_gates_wiedemann"] > 100.0
    assert r_m2 is not None and r_m2["log2_gates_wiedemann"] > 100.0


def test_audit_m5_toy_R8_truncated_ring_exact_rank() -> None:
    # Verify R^{(8)} (max_exp=8) on toy char-2 UOV (n=4, m=3, o=1) at d=4
    uov = generate_uov(q=16, n=4, m=3, o=1, seed=9)
    F = uov.field
    th8 = theoretical_truncated_hilbert_series(4, 3, 1, p=2, ell=3, max_deg=4)
    M8, _ = build_truncated_macaulay_matrix(F, 4, 4, uov.P_mats, max_exp=8)
    assert M8.shape[1] - F.rank(M8) == th8[4]["predicted_nullity"]

