"""Public cocycle lattice constructions, HAWK-n benchmark, Prime-conductor
sigma_{-1} reduction + class-number-free totally-real cascade, and
Composite-conductor (m = pq, 4p, 8p) tensor-product cocycle analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix

from research.algebraic_lattice.cyclotomic import (
    CyclotomicRing,
    exact_det,
    get_ring,
    primitive_nullspace,
)
from research.algebraic_lattice.lattice_algos import (
    DucasTrace,
    ducas_block_reduction,
    exact_svp_gram,
    gram_to_float,
    lll_gram,
)


@dataclass
class CocycleLattice:
    """Publicly constructible tau-cocycle lattice inside M_2(O_m)."""

    m: int
    n: int
    tau_k: int
    eig_signs: Tuple[int, int]
    rank: int
    basis: np.ndarray  # shape (4n, rank), exact integer columns
    gram_raw: np.ndarray  # shape (rank, rank), exact integer Gram of Tr_K Tr_M2(X* Q X tau(Q)^{-1})
    gram_full: np.ndarray  # shape (4n, 4n), full ambient quadratic form
    phi1: np.ndarray
    phi2: np.ndarray


def build_cocycle_lattice(
    ring: CyclotomicRing,
    Q: Sequence[Sequence[np.ndarray]],
    tau_k: int,
    eig_signs: Tuple[int, int] = (1, 1),
) -> CocycleLattice:
    """Construct the exact public tau-cocycle lattice from Q alone.

    Uses the two commuting Z-linear involutions on M_2(O_m):
        Phi_1(X) = Q^{-1} tau(X)^* tau(Q)
        Phi_2(X) = tau(adj(X))
    and the public Frobenius-twisted quadratic form:
        q(X) = Tr_{K_m/Q}(Tr_{M_2}(X^* Q X tau(Q)^{-1})).
    """
    n = ring.n
    tau = ring.galois_matrix(tau_k)
    if not np.array_equal(tau @ tau, np.eye(n, dtype=object)):
        raise ValueError(f"tau_k={tau_k} does not have order 2 in (Z/{ring.m}Z)^x")

    Q_inv = ring.mat_adj(Q)
    tauQ = ring.mat_gal(Q, tau)
    tauQ_inv = ring.mat_adj(tauQ)

    Phi1 = np.zeros((4 * n, 4 * n), dtype=object)
    Phi2 = np.zeros((4 * n, 4 * n), dtype=object)
    G_full = np.zeros((4 * n, 4 * n), dtype=object)

    for idx in range(4 * n):
        e = np.zeros(4 * n, dtype=object)
        e[idx] = 1
        X = ring.unpack_mat2(e)
        p1 = ring.mat_mul(ring.mat_mul(Q_inv, ring.mat_star(ring.mat_gal(X, tau))), tauQ)
        p2 = ring.mat_gal(ring.mat_adj(X), tau)
        Phi1[:, idx] = ring.pack_mat2(p1)
        Phi2[:, idx] = ring.pack_mat2(p2)

        W = ring.mat_mul(ring.mat_mul(Q, X), tauQ_inv)
        for a in range(2):
            for b in range(2):
                block = (2 * a + b) * n
                G_full[block : block + n, idx] = ring.trace_gram @ W[a][b]

    I4n = np.eye(4 * n, dtype=object)
    s1, s2 = eig_signs
    stacked = np.vstack([Phi1 - s1 * I4n, Phi2 - s2 * I4n])
    L_basis = primitive_nullspace(stacked)
    rank = L_basis.shape[1]
    G_L = L_basis.T @ G_full @ L_basis

    return CocycleLattice(
        m=ring.m,
        n=n,
        tau_k=tau_k,
        eig_signs=eig_signs,
        rank=rank,
        basis=L_basis,
        gram_raw=G_L,
        gram_full=G_full,
        phi1=Phi1,
        phi2=Phi2,
    )


def symplectic_complete_from_unit_col(
    ring: CyclotomicRing,
    Q: Sequence[Sequence[np.ndarray]],
    v1: Sequence[np.ndarray],
) -> List[List[np.ndarray]]:
    """Given v1 in O_m^2 with v1^* Q v1 = 1 in O_m, recover equivalent secret key
    B_tilde in SL_2(O_m) with B_tilde^* B_tilde = Q in 3 lines of exact arithmetic.
    """
    w0 = ring.mul(Q[0][0], v1[0]) + ring.mul(Q[0][1], v1[1])
    w1 = ring.mul(Q[1][0], v1[0]) + ring.mul(Q[1][1], v1[1])
    # Check v1^* Q v1 == 1
    norm_elem = ring.mul(ring.conj(v1[0]), w0) + ring.mul(ring.conj(v1[1]), w1)
    if not np.array_equal(norm_elem, ring.one()):
        raise ValueError("v1 does not satisfy v1^* Q v1 = 1 in O_m")
    # Second column v2 = (-w1^*, w0^*)^T gives M = [v1, v2] with det(M) = 1, M^* Q M = I_2
    M = [[v1[0].copy(), -ring.conj(w1)], [v1[1].copy(), ring.conj(w0)]]
    B_tilde = ring.mat_adj(M)
    return B_tilde


def eigenspace_of_semilinear_involution(
    ring: CyclotomicRing,
    X: Sequence[Sequence[np.ndarray]],
    tau_k: int,
    sign: int = 1,
) -> np.ndarray:
    """Compute exact primitive Z-basis (columns in Z^{2n}) for {v in O_m^2 : X tau(v) = sign * v}."""
    n = ring.n
    tau = ring.galois_matrix(tau_k)
    Alpha = np.zeros((2 * n, 2 * n), dtype=object)
    for j in range(2 * n):
        ej = np.zeros(2 * n, dtype=object)
        ej[j] = 1
        tv0, tv1 = tau @ ej[:n], tau @ ej[n:]
        Alpha[:n, j] = ring.mul(X[0][0], tv0) + ring.mul(X[0][1], tv1)
        Alpha[n:, j] = ring.mul(X[1][0], tv0) + ring.mul(X[1][1], tv1)
    I2n = np.eye(2 * n, dtype=object)
    return primitive_nullspace(Alpha - sign * I2n)


def verify_hawk_isometry(
    n: int,
    seed: int = 2026,
    steps: int = 3,
) -> Dict[str, object]:
    """Independently verify HAWK-n (m = 2n) tau-cocycle lattice isometry to
    Z^{n/2+1} (+) sqrt(2) Z^{n/2-1} purely from public key Q = B^* B.
    """
    m = 2 * n
    ring = get_ring(m)
    tau_k = n + 1  # zeta -> -zeta
    rng = np.random.default_rng(seed)
    B = ring.random_sl2(rng, steps=steps, coeff_bound=1, sparse=min(n, 4))
    Q = ring.public_gram(B)

    coc = build_cocycle_lattice(ring, Q, tau_k=tau_k, eig_signs=(1, 1))
    assert coc.rank == n

    # Exact normalized determinant: det(G_raw / (2n)) == 2^{n/2 - 1}
    det_raw = exact_det(coc.gram_raw)
    det_norm = sp.Rational(det_raw, (2 * n) ** n)
    expected_det_norm = 2 ** (n // 2 - 1)
    assert det_norm == expected_det_norm

    # Verify secret coordinate map Y = B X tau(B)^{-1} gives exact diagonal Gram diag(1^{n/2+1}, 2^{n/2-1})
    tau = ring.galois_matrix(tau_k)
    B_tau_inv = ring.mat_adj(ring.mat_gal(B, tau))

    # Build canonical Y-basis of Z^{n/2+1} (+) sqrt(2) Z^{n/2-1}:
    # a in O^{sigma_{n-1}}: 1 and zeta^k + (-1)^{k+1} zeta^{n-k} (1 <= k < n/2)
    # b in O^{tau=-1}: zeta^{2j+1} (0 <= j < n/2)
    Y_vecs_X = []
    # a = 1, b = 0 -> Y = I_2
    Y_canon_mats = []
    a_basis = [ring.one()]
    for k in range(1, n // 2):
        v = ring.zero()
        v[k] = 1
        v[n - k] = (-1) ** (k + 1)
        a_basis.append(v)
    b_basis = []
    for k in range(1, n, 2):
        v = ring.zero()
        v[k] = 1
        b_basis.append(v)

    for a in a_basis:
        Y_canon_mats.append([[a, ring.zero()], [ring.zero(), ring.conj(a)]])
    for b in b_basis:
        Y_canon_mats.append([[ring.zero(), b], [-ring.conj(b), ring.zero()]])

    B_inv = ring.mat_adj(B)
    tauB = ring.mat_gal(B, tau)
    X_canon_cols = []
    for Y in Y_canon_mats:
        X = ring.mat_mul(ring.mat_mul(B_inv, Y), tauB)
        v = ring.pack_mat2(X)
        # Verify v lies in the public eigenspace
        assert np.array_equal(coc.phi1 @ v, v)
        assert np.array_equal(coc.phi2 @ v, v)
        X_canon_cols.append(v)
    X_canon = np.column_stack(X_canon_cols)  # 4n x n

    # Check that X_canon and coc.basis span the EXACT same Z-lattice (unimodular change of basis)
    # Since coc.basis is primitive, solve coc.basis @ U = X_canon over ZZ
    G_canon_norm = (X_canon.T @ coc.gram_full @ X_canon) // (2 * n)
    diag_expected = [1] + [2] * (n // 2 - 1) + [1] * (n // 2)
    assert np.array_equal(G_canon_norm, np.diag(np.array(diag_expected, dtype=object)))

    # Verify U = (coc.basis^T coc.basis)^{-1} coc.basis^T X_canon is integer unimodular!
    # Solve over QQ using DomainMatrix
    dm_L = DomainMatrix([[ZZ(int(x)) for x in row] for row in coc.basis], (4 * n, n), ZZ).to_field()
    dm_X = DomainMatrix([[ZZ(int(x)) for x in row] for row in X_canon], (4 * n, n), ZZ).to_field()
    # Since columns are independent, (L^T L)^{-1} (L^T X) = U
    U_dm = (dm_L.transpose() * dm_L).inv() * (dm_L.transpose() * dm_X)
    U_int = np.zeros((n, n), dtype=object)
    for i in range(n):
        for j in range(n):
            el = U_dm[i, j].element
            assert int(el.denominator) == 1, "Change of basis is not integral!"
            U_int[i, j] = int(el.numerator)
    det_U = exact_det(U_int)
    assert abs(det_U) == 1, f"Not unimodular: det(U) = {det_U}"
    assert np.array_equal(coc.basis @ U_int, X_canon)

    return {
        "n": n,
        "m": m,
        "rank": coc.rank,
        "det_norm": int(det_norm),
        "expected_det_norm": expected_det_norm,
        "unit_dirs": diag_expected.count(1),
        "sqrt2_dirs": diag_expected.count(2),
        "isometry_unimodular_det": det_U,
        "cocycle": coc,
        "B": B,
        "Q": Q,
    }


def hawk_recover_key_from_public_Q(
    ring: CyclotomicRing,
    Q: Sequence[Sequence[np.ndarray]],
    use_ducas: bool = True,
) -> Dict[str, object]:
    """End-to-end HAWK-n key recovery from public Q alone via SVP in dimension <= n/2 + 1.

    1. Constructs tau-cocycle lattice L_tau (rank n, isometric to Z^{n/2+1} (+) sqrt(2) Z^{n/2-1}).
    2. Recovers a shortest vector X (norm^2 = 2n raw) via Ducas block reduction (SVP dim <= n/2 + 1).
    3. Extracts order-2 lattice automorphism alpha(v) = X tau(v) and its +/-1 eigenspaces E_+, E_-.
    4. Handles BOTH shortest-vector types (Y = +/-I_2 -> E_+ isometric to Z^n; Y = Y_j -> E_+ isometric
       to sqrt(2) Z^n), solving the rank-n hypercubic lattice via Ducas in SVP dim <= n/2 + 1,
       and recovers an exact equivalent secret key B_tilde in SL_2(O_{2n}) with B_tilde^* B_tilde = Q.
    """
    n = ring.n
    tau_k = n + 1
    coc = build_cocycle_lattice(ring, Q, tau_k=tau_k, eig_signs=(1, 1))
    assert coc.rank == n

    if use_ducas:
        trace_coc = ducas_block_reduction(
            coc.gram_raw, k=n // 2, target_norm_sq=float(2 * n), initial_lll=True
        )
        c_vec = trace_coc.found_vector
        max_svp_used = trace_coc.max_svp_dim
    else:
        c_vec, _ = exact_svp_gram(coc.gram_raw)
        trace_coc = None
        max_svp_used = n

    x_flat = coc.basis @ c_vec
    X = ring.unpack_mat2(x_flat)

    # Verify X is a valid tau-cocycle: X * tau(X) = I_2 and X^* Q X = tau(Q)
    tau = ring.galois_matrix(tau_k)
    prod = ring.mat_mul(X, ring.mat_gal(X, tau))
    assert np.array_equal(prod[0][0], ring.one()) and np.array_equal(prod[0][1], ring.zero())
    assert np.array_equal(prod[1][0], ring.zero()) and np.array_equal(prod[1][1], ring.one())
    q_check = ring.mat_mul(ring.mat_mul(ring.mat_star(X), Q), X)
    tauQ = ring.mat_gal(Q, tau)
    for i in range(2):
        for j in range(2):
            assert np.array_equal(q_check[i][j], tauQ[i][j])

    # Compute +1 and -1 eigenspaces of alpha(v) = X tau(v) on O_{2n}^2
    G_mod = ring.module_gram_matrix(Q)
    E_plus = eigenspace_of_semilinear_involution(ring, X, tau_k, sign=1)
    E_minus = eigenspace_of_semilinear_involution(ring, X, tau_k, sign=-1)
    assert E_plus.shape == (2 * n, n) and E_minus.shape == (2 * n, n)

    G_plus = E_plus.T @ G_mod @ E_plus
    det_plus = exact_det(G_plus)
    # In raw trace Tr_{K/Q}(v^* Q v) = n * ||w||^2:
    # Case A (Y = +/-I_2): E_+ isometric to sqrt(n) Z^n -> det(G_plus) = n^n, target_norm_sq = n
    # Case B (Y = Y_j):    E_+ isometric to sqrt(2n) Z^n -> det(G_plus) = (2n)^n, target_norm_sq = 2n
    if det_plus == n**n:
        case = "A_diagonal_Y_pm_I"
        trace_e = ducas_block_reduction(
            G_plus, k=n // 2, target_norm_sq=float(n), initial_lll=True
        )
        max_svp_used = max(max_svp_used, trace_e.max_svp_dim)
        v_raw = E_plus @ trace_e.found_vector
        v1 = [v_raw[:n], v_raw[n:]]
        B_tilde = symplectic_complete_from_unit_col(ring, Q, v1)
    elif det_plus == (2 * n) ** n:
        case = "B_offdiag_Y_j"
        G_minus = E_minus.T @ G_mod @ E_minus
        trace_p = ducas_block_reduction(
            G_plus, k=n // 2, target_norm_sq=float(2 * n), initial_lll=True
        )
        trace_m = ducas_block_reduction(
            G_minus, k=n // 2, target_norm_sq=float(2 * n), initial_lll=True
        )
        max_svp_used = max(max_svp_used, trace_p.max_svp_dim, trace_m.max_svp_dim)
        u_p = E_plus @ trace_p.found_vector
        u_m = E_minus @ trace_m.found_vector

        def try_recombine(vec_p: np.ndarray, vec_m: np.ndarray):
            vp0, vp1 = vec_p[:n], vec_p[n:]
            vm0, vm1 = vec_m[:n], vec_m[n:]
            for shift in range(0, 2 * n, 2):
                zk = ring.zeta_pow(shift)
                s0 = vp0 + ring.mul(zk, vm0)
                s1 = vp1 + ring.mul(zk, vm1)
                if all(int(c) % 2 == 0 for c in s0) and all(int(c) % 2 == 0 for c in s1):
                    h0 = np.array([int(c) // 2 for c in s0], dtype=object)
                    h1 = np.array([int(c) // 2 for c in s1], dtype=object)
                    w0 = ring.mul(Q[0][0], h0) + ring.mul(Q[0][1], h1)
                    w1 = ring.mul(Q[1][0], h0) + ring.mul(Q[1][1], h1)
                    ne = ring.mul(ring.conj(h0), w0) + ring.mul(ring.conj(h1), w1)
                    if np.array_equal(ne, ring.one()):
                        return symplectic_complete_from_unit_col(ring, Q, [h0, h1])
            return None

        B_tilde = try_recombine(u_p, u_m)
        if B_tilde is None:
            # u_m had opposite parity to u_p; restrict E_minus to the orthogonal complement
            # of O_n * u_m = span{zeta^{2j} u_m : 0 <= j < n/2} (rank n/2!) and solve SVP in dim n/2.
            orbit_cols = []
            for j in range(0, n, 2):
                z2j = ring.zeta_pow(j)
                orbit_cols.append(
                    np.concatenate([ring.mul(z2j, u_m[:n]), ring.mul(z2j, u_m[n:])])
                )
            Orbit = np.column_stack(orbit_cols)  # 2n x (n/2)
            # Orthogonal complement inside E_minus: {y in Z^n : Orbit^T G_mod E_minus y = 0}
            orth_eq = Orbit.T @ G_mod @ E_minus  # (n/2) x n
            Y_comp = primitive_nullspace(orth_eq)  # n x (n/2)
            assert Y_comp.shape == (n, n // 2)
            E_minus_comp = E_minus @ Y_comp
            G_comp = E_minus_comp.T @ G_mod @ E_minus_comp
            c_comp, _ = exact_svp_gram(G_comp)
            max_svp_used = max(max_svp_used, n // 2)
            u_m2 = E_minus_comp @ c_comp
            B_tilde = try_recombine(u_p, u_m2)
        assert B_tilde is not None, "Failed to recombine E_+ and E_- shortest vectors"
    else:
        raise RuntimeError(f"Unexpected det(G_plus) = {det_plus}")

    # Verify recovered key is an exact equivalent key: det(B_tilde) = 1 and B_tilde^* B_tilde = Q
    assert np.array_equal(ring.mat_det(B_tilde), ring.one())
    Q_rec = ring.public_gram(B_tilde)
    for i in range(2):
        for j in range(2):
            assert np.array_equal(Q_rec[i][j], Q[i][j])

    return {
        "n": n,
        "case": case,
        "max_svp_dim": max_svp_used,
        "cocycle_matrix": X,
        "cocycle_trace": trace_coc,
        "B_recovered": B_tilde,
    }


def prime_conductor_sigma_minus1_recovery(
    p: int,
    seed: int = 2026,
    steps: int = 2,
    initial_lll_stage1: bool = False,
) -> Dict[str, object]:
    """Theorem 1 Verification: Universal complex-conjugation (sigma_{-1}) cocycle
    reduction on prime-conductor Module-LIP over K_p = Q(zeta_p).

    - Stage 1 (ALL odd primes p >= 5): Builds L_{sigma_{-1}}^{(+,+)} of rank 3n/2
      isometric to A_{p-1}^* (+) sqrt(2) Z^{(p-1)/2}, recovers X_1 = +/- B_tilde^{-1} conj(B_tilde)
      via Ducas block reduction in SVP dimension floor(3n/4) + 1.
    - Stage 2 (ALL odd primes p >= 5): Extracts real eigenspace V = B_tilde^{-1} (O_p^+)^2
      (distinguished from imaginary eigenspace by exact factor p^2 in det^2).
    - Stage 3 (p == 1 mod 4): Class-number-free totally-real cascade! Uses an order-4 lift
      tau_hat (tau_hat^2 = sigma_{-1}) to build L_{tau^+}(V) of rank n/2 purely from (Q, X_1, V),
      recovers X_2 = +/- B_tilde^{-1} tau_hat(B_tilde) in SVP dim n/2, extracts fixed space W of
      rank n/2, recovers a unit column in SVP dim n/2, and completes B_tilde in SL_2(O_p)
      with B_tilde^* B_tilde = Q!
    - For p == 3 mod 4: Recovers B_tilde from V (rank n) and logs exact Stage 1 vs Stage 3 dims.
    """
    if p < 5 or not sp.isprime(p):
        raise ValueError(f"Expected odd prime p >= 5, got {p}")
    ring = get_ring(p)
    n = ring.n  # p - 1
    rng = np.random.default_rng(seed)
    B = ring.random_sl2(rng, steps=steps, coeff_bound=1, sparse=min(n, 4))
    Q = ring.public_gram(B)

    # --- Stage 1: Construct L_{sigma_{-1}}^{(+,+)} purely from Q ---
    coc = build_cocycle_lattice(ring, Q, tau_k=p - 1, eig_signs=(1, 1))
    expected_rank = (3 * n) // 2
    assert coc.rank == expected_rank

    # Verify exact determinant of normalized Gram G_raw / (2p) equals 2^{n/2} / p
    det_raw = exact_det(coc.gram_raw)
    det_norm = sp.Rational(det_raw, (2 * p) ** expected_rank)
    expected_det_norm = sp.Rational(2 ** (n // 2), p)
    assert det_norm == expected_det_norm

    # Ducas block reduction with k = floor(3n/4), max SVP dim = floor(3n/4) + 1
    k1 = (3 * n) // 4
    # Target raw norm^2 of shortest vector (diag(zeta_p^c, zeta_p^{-c})) is 2*(p-1) = 2*n
    target_raw = float(2 * n)
    trace1 = ducas_block_reduction(
        coc.gram_raw, k=k1, target_norm_sq=target_raw, initial_lll=initial_lll_stage1
    )
    assert abs(trace1.found_norm_sq - target_raw) < 1e-6
    assert trace1.max_svp_dim == k1 + 1

    # Verify every contraction step obeys our proved bound <= 1/2 + 1/p
    proved_bound = 0.5 + 1.0 / p
    for ratio in trace1.contraction_ratios:
        assert ratio <= proved_bound + 1e-6

    X1 = ring.unpack_mat2(coc.basis @ trace1.found_vector)
    # Verify X1 conj(X1) = I_2 and X1^* Q X1 = conj(Q)
    prod1 = ring.mat_mul(X1, ring.mat_gal(X1, ring.conj_mat))
    assert np.array_equal(prod1[0][0], ring.one()) and np.array_equal(prod1[0][1], ring.zero())
    assert np.array_equal(prod1[1][0], ring.zero()) and np.array_equal(prod1[1][1], ring.one())

    # --- Stage 2: Extract E_real = B_tilde^{-1} (O_p^+)^2 ---
    G_mod = ring.module_gram_matrix(Q)
    E_plus = eigenspace_of_semilinear_involution(ring, X1, p - 1, sign=1)
    E_minus = eigenspace_of_semilinear_involution(ring, X1, p - 1, sign=-1)
    det_p = exact_det(E_plus.T @ G_mod @ E_plus)
    det_m = exact_det(E_minus.T @ G_mod @ E_minus)

    # Real eigenspace has det^2 smaller by exact factor p^2!
    if det_p * (p * p) == det_m:
        V_basis = E_plus
        X1_signed = X1
    elif det_m * (p * p) == det_p:
        V_basis = E_minus
        X1_signed = [[-X1[i][j] for j in range(2)] for i in range(2)]
    else:
        raise RuntimeError(f"Unexpected determinant ratio: det_p={det_p}, det_m={det_m}")

    G_V = V_basis.T @ G_mod @ V_basis
    det_V_norm = sp.Rational(exact_det(G_V), p**n)
    assert det_V_norm == sp.Rational(2**n, p * p)

    # --- Stage 3 ---
    if p % 4 == 1:
        # Class-number-free totally-real cascade!
        g_ord4 = next(a for a in range(2, p) if pow(a, 2, p) == p - 1)
        tau_hat = ring.galois_matrix(g_ord4)
        Qbar_inv = ring.mat_adj(ring.mat_gal(Q, ring.conj_mat))
        tauQ = ring.mat_gal(Q, tau_hat)
        tauQ_inv = ring.mat_adj(tauQ)

        Phi1_3 = np.zeros((4 * n, 4 * n), dtype=object)
        Phi2_3 = np.zeros((4 * n, 4 * n), dtype=object)
        G3_full = np.zeros((4 * n, 4 * n), dtype=object)
        for idx in range(4 * n):
            e = np.zeros(4 * n, dtype=object)
            e[idx] = 1
            X = ring.unpack_mat2(e)
            p1 = ring.mat_mul(
                ring.mat_mul(
                    ring.mat_mul(X1_signed, Qbar_inv),
                    ring.mat_star(ring.mat_gal(X, tau_hat)),
                ),
                tauQ,
            )
            p2 = ring.mat_mul(X1_signed, ring.mat_gal(ring.mat_adj(X), tau_hat))
            Phi1_3[:, idx] = ring.pack_mat2(p1)
            Phi2_3[:, idx] = ring.pack_mat2(p2)

            W = ring.mat_mul(ring.mat_mul(Q, X), tauQ_inv)
            for a in range(2):
                for b in range(2):
                    block = (2 * a + b) * n
                    G3_full[block : block + n, idx] = ring.trace_gram @ W[a][b]

        # Build alpha_1 matrix for V = ker(Alpha1 - I)
        Alpha1 = np.zeros((2 * n, 2 * n), dtype=object)
        for j in range(2 * n):
            ej = np.zeros(2 * n, dtype=object)
            ej[j] = 1
            cv0, cv1 = ring.conj_mat @ ej[:n], ring.conj_mat @ ej[n:]
            Alpha1[:n, j] = ring.mul(X1_signed[0][0], cv0) + ring.mul(X1_signed[0][1], cv1)
            Alpha1[n:, j] = ring.mul(X1_signed[1][0], cv0) + ring.mul(X1_signed[1][1], cv1)

        T2 = np.zeros((2 * n, 2 * n), dtype=object)
        T2[:n, :n] = tau_hat
        T2[n:, n:] = tau_hat
        ImA = np.eye(2 * n, dtype=object) - Alpha1

        # Build integer constraint matrix: Phi1_3 - I = 0, Phi2_3 - I = 0, and (I - Alpha1) X (T2 v) = 0
        I4n = np.eye(4 * n, dtype=object)
        blocks = [Phi1_3 - I4n, Phi2_3 - I4n]
        for col_idx in range(V_basis.shape[1]):
            w = T2 @ V_basis[:, col_idx]
            Mw0 = ring.mul_matrix(w[:n])
            Mw1 = ring.mul_matrix(w[n:])
            Act = np.zeros((2 * n, 4 * n), dtype=object)
            Act[:n, 0:n] = Mw0
            Act[:n, n : 2 * n] = Mw1
            Act[n:, 2 * n : 3 * n] = Mw0
            Act[n:, 3 * n : 4 * n] = Mw1
            blocks.append(ImA @ Act)

        L3_basis = primitive_nullspace(np.vstack(blocks))
        assert L3_basis.shape[1] == n // 2
        G_L3 = L3_basis.T @ G3_full @ L3_basis

        # Solve exact SVP on L3 (dimension n/2 < floor(3n/4) + 1!)
        c3, nsq3 = exact_svp_gram(G_L3)
        assert abs(nsq3 - 2 * n) < 1e-6
        X2 = ring.unpack_mat2(L3_basis @ c3)

        # Stage 3b: Restrict alpha_2(v) = X2 tau_hat(v) to V (rank n -> fixed space W of rank n/2)
        Alpha2 = np.zeros((2 * n, 2 * n), dtype=object)
        for j in range(2 * n):
            ej = np.zeros(2 * n, dtype=object)
            ej[j] = 1
            tv0, tv1 = tau_hat @ ej[:n], tau_hat @ ej[n:]
            Alpha2[:n, j] = ring.mul(X2[0][0], tv0) + ring.mul(X2[0][1], tv1)
            Alpha2[n:, j] = ring.mul(X2[1][0], tv0) + ring.mul(X2[1][1], tv1)

        # Solve (Alpha2 - s * I) @ V_basis @ y = 0 for s in (+1, -1); pick the one with shortest vector norm == n!
        W_plus_y = primitive_nullspace((Alpha2 - np.eye(2 * n, dtype=object)) @ V_basis)
        W_minus_y = primitive_nullspace((Alpha2 + np.eye(2 * n, dtype=object)) @ V_basis)
        assert W_plus_y.shape[1] == n // 2 and W_minus_y.shape[1] == n // 2

        Wp = V_basis @ W_plus_y
        Wm = V_basis @ W_minus_y
        Gp = Wp.T @ G_mod @ Wp
        Gm = Wm.T @ G_mod @ Wm

        # Solve exact SVP on both (dim n/2 < floor(3n/4) + 1); the fixed real subfield has lambda_1^2 = n!
        cp, nsq_p = exact_svp_gram(Gp)
        cm, nsq_m = exact_svp_gram(Gm)
        if abs(nsq_p - n) < 1e-6:
            v_raw = Wp @ cp
        elif abs(nsq_m - n) < 1e-6:
            v_raw = Wm @ cm
        else:
            raise RuntimeError(f"Expected lambda_1^2 = {n}, got {nsq_p}, {nsq_m}")

        B_tilde = symplectic_complete_from_unit_col(ring, Q, [v_raw[:n], v_raw[n:]])
        stage3_svp_dim = n // 2
        stage3_rank = n // 2
    else:
        # p == 3 mod 4: K_p^+ has odd degree (p-1)/2 (no involution in Gal(K_p^+/Q))
        # Direct SVP on V (rank n) recovers unit column with norm^2 = n
        cv, nsq_v = exact_svp_gram(G_V)
        assert abs(nsq_v - n) < 1e-6
        v_raw = V_basis @ cv
        B_tilde = symplectic_complete_from_unit_col(ring, Q, [v_raw[:n], v_raw[n:]])
        stage3_svp_dim = n
        stage3_rank = n

    # Final verification: B_tilde in SL_2(O_p) and B_tilde^* B_tilde == Q
    assert np.array_equal(ring.mat_det(B_tilde), ring.one())
    Q_rec = ring.public_gram(B_tilde)
    for i in range(2):
        for j in range(2):
            assert np.array_equal(Q_rec[i][j], Q[i][j])

    return {
        "p": p,
        "n": n,
        "p_mod_4": p % 4,
        "stage1_rank": coc.rank,
        "stage1_max_svp_dim": trace1.max_svp_dim,
        "stage1_iters": trace1.iterations,
        "stage1_max_contraction": max(trace1.contraction_ratios) if trace1.contraction_ratios else 0.0,
        "stage1_proved_bound": proved_bound,
        "stage2_det_ratio_exact": p * p,
        "stage3_rank": stage3_rank,
        "stage3_svp_dim": stage3_svp_dim,
        "overall_max_svp_dim": max(trace1.max_svp_dim, stage3_svp_dim),
        "B_recovered": B_tilde,
    }


def analyze_composite_pq_asymmetry(
    p: int,
    q: int,
    seed: int = 2026,
) -> Dict[str, object]:
    """Verify exact tensor-product isometry and covolume asymmetry for m = p*q (p < q odd primes).

    For m = pq, G[2] = {1, tau_1, tau_2, sigma_{-1}} is Klein-4:
    - tau_1 = (-1, +1) mod (p, q): conjugates zeta_p, fixes zeta_q
    - tau_2 = (+1, -1) mod (p, q): fixes zeta_p, conjugates zeta_q
    Proves exact formulas:
        det(L_{tau_1})^2 = 2^n / (p^{(q-1)/2} * q^{3(p-1)/2})
        det(L_{tau_2})^2 = 2^n / (q^{(p-1)/2} * p^{3(q-1)/2})
        det(L_{tau_1})^2 / det(L_{tau_2})^2 = p^{q-1} / q^{p-1} > 1 (for p < q).
    Also verifies the public isometry X -> X J tau_2(Q) mapping L_{tau_1}^{(+,+)} onto L_{tau_2}^{(-,-)}.
    """
    assert p < q and sp.isprime(p) and sp.isprime(q) and p % 2 == 1 and q % 2 == 1
    m = p * q
    ring = get_ring(m)
    n = ring.n  # (p - 1)(q - 1)
    rng = np.random.default_rng(seed)
    B = ring.random_sl2(rng, steps=2, coeff_bound=1, sparse=min(n, 4))
    Q = ring.public_gram(B)

    # Find tau_1 = (-1, +1) mod (p, q) and tau_2 = (+1, -1) mod (p, q)
    tau1 = next(k for k in ring.involutions() if k % p == p - 1 and k % q == 1)
    tau2 = next(k for k in ring.involutions() if k % p == 1 and k % q == q - 1)
    assert (tau1 * tau2) % m == m - 1  # tau_1 * tau_2 = sigma_{-1}

    coc1 = build_cocycle_lattice(ring, Q, tau_k=tau1, eig_signs=(1, 1))
    coc2 = build_cocycle_lattice(ring, Q, tau_k=tau2, eig_signs=(1, 1))
    coc2_mm = build_cocycle_lattice(ring, Q, tau_k=tau2, eig_signs=(-1, -1))
    assert coc1.rank == n and coc2.rank == n and coc2_mm.rank == n

    # Exact normalized determinants (divide raw Gram by 2*m = 2*p*q)
    denom = 2 * m
    det1_norm = sp.Rational(exact_det(coc1.gram_raw), denom**n)
    det2_norm = sp.Rational(exact_det(coc2.gram_raw), denom**n)
    det2_mm_norm = sp.Rational(exact_det(coc2_mm.gram_raw), denom**n)

    exp_det1 = sp.Rational(2**n, (p ** ((q - 1) // 2)) * (q ** (3 * (p - 1) // 2)))
    exp_det2 = sp.Rational(2**n, (q ** ((p - 1) // 2)) * (p ** (3 * (q - 1) // 2)))
    assert det1_norm == exp_det1
    assert det2_norm == exp_det2
    assert det2_mm_norm == det1_norm  # Public isometry L_{tau_1}^{(+,+)} ~= L_{tau_2}^{(-,-)}!

    ratio = det1_norm / det2_norm
    expected_ratio = sp.Rational(p ** (q - 1), q ** (p - 1))
    assert ratio == expected_ratio and ratio > 1

    # Verify explicitly that X -> X J tau_2(Q) maps EVERY basis vector of L_{tau_1}^{(+,+)} into L_{tau_2}^{(-,-)}
    J = [[ring.zero(), -ring.one()], [ring.one(), ring.zero()]]
    tau2Q = ring.mat_gal(Q, ring.galois_matrix(tau2))
    J_tau2Q = ring.mat_mul(J, tau2Q)
    for col in range(n):
        X = ring.unpack_mat2(coc1.basis[:, col])
        X_prime = ring.mat_mul(X, J_tau2Q)
        v_prime = ring.pack_mat2(X_prime)
        assert np.array_equal(coc2_mm.phi1 @ v_prime, -v_prime)
        assert np.array_equal(coc2_mm.phi2 @ v_prime, -v_prime)
        # And exact isometry of quadratic form!
        n1 = int(coc1.basis[:, col] @ coc1.gram_full @ coc1.basis[:, col])
        n2 = int(v_prime @ coc2_mm.gram_full @ v_prime)
        assert n1 == n2

    return {
        "m": m,
        "p": p,
        "q": q,
        "n": n,
        "tau1": tau1,
        "tau2": tau2,
        "det1_norm": det1_norm,
        "det2_norm": det2_norm,
        "asymmetry_ratio": ratio,
        "det_ratio_float": float(ratio),
        "isometry_verified": True,
    }
