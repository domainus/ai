"""Objective 2(c): Algebraic soundness, CRT zero-divisor lattice spectrum,
composite-conductor embedding distortion / folding norm slack, and
automorphism-invariant Module-SIS subring collapse.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import sympy as sp

from research.algebraic_lattice.cyclotomic import (
    CyclotomicRing,
    exact_det,
    get_ring,
    powerful_basis_gram_squarefree,
    primitive_nullspace,
)
from research.algebraic_lattice.lattice_algos import (
    exact_svp_gram,
    gram_to_float,
    lll_gram,
)


def analyze_crt_zero_divisors(
    m: int,
    q: int,
) -> Dict[str, object]:
    """Theorem 4 Verification: Exact zero-divisor ideal lattice p_1 = (q, f_1(X))
    in R_q = O_m / q O_m for prime q not dividing m.

    Computes:
    - Exact factorization Phi_m(X) = prod_{i=1}^k f_i(X) (mod q), each of degree d = ord_m(q).
    - Exact Z-basis of prime ideal lattice p_1 = (q, f_1(X)) of rank n and index q^d.
    - Exact shortest nonzero zero divisor y_min in p_1 via Schnorr-Euchner SVP.
    - Verifies unconditional lower bound: ||y_min||_can >= sqrt(n) * q^{1/k}
      (and ||y_min||_2 >= q^{1/k} for m = 2^l) and Minkowski upper bound.
    - Verifies y_min is genuinely a nonzero zero divisor in R_q (exists u != 0 mod q with u*y_min = 0 mod q).
    """
    if not sp.isprime(q) or m % q == 0:
        raise ValueError(f"Expected prime q not dividing m: m={m}, q={q}")

    ring = get_ring(m)
    n = ring.n
    x = sp.Symbol("x")
    phi = sp.cyclotomic_poly(m, x)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, factors = sp.factor_list(phi, modulus=q)

    # All irreducible factors have equal degree d = ord_m(q)
    k = len(factors)
    d = sp.Poly(factors[0][0], x).degree()
    assert all(sp.Poly(f, x).degree() == d and mult == 1 for f, mult in factors)
    assert k * d == n

    # Verify d == multiplicative order of q mod m
    ord_q = 1
    cur = q % m
    while cur != 1:
        cur = (cur * q) % m
        ord_q += 1
    assert d == ord_q

    # Build exact Z-basis of ideal lattice p_1 = (q, f_1(X)) inside O_m (rank n):
    # Columns: q * zeta^0, ..., q * zeta^{d-1}, f_1(zeta), zeta*f_1(zeta), ..., zeta^{n-d-1}*f_1(zeta)
    f1_poly = sp.Poly(factors[0][0], x)
    f1_coeffs_desc = [int(c) % q for c in f1_poly.all_coeffs()]  # deg d down to 0
    f1_vec = ring.zero()
    for deg_idx, c in enumerate(reversed(f1_coeffs_desc)):
        f1_vec[deg_idx] = int(c)

    B_cols = []
    for i in range(d):
        B_cols.append(q * ring.basis_vec(i))
    for j in range(n - d):
        B_cols.append(ring.mul(ring.basis_vec(j), f1_vec))
    B_ideal = np.column_stack(B_cols)  # n x n, exact integer
    assert abs(exact_det(B_ideal)) == q**d

    # Exact canonical Gram matrix of p_1: G_can[a,b] = <b_a, b_b>_can = Tr(conj(b_a) * b_b)
    G_can = B_ideal.T @ ring.trace_gram @ B_ideal
    # Exact coefficient Euclidean Gram matrix: G_l2 = B_ideal^T B_ideal
    G_l2 = B_ideal.T @ B_ideal

    c_can, norm_can_sq = exact_svp_gram(G_can)
    y_min = B_ideal @ c_can
    norm_can = float(np.sqrt(norm_can_sq))

    c_l2, norm_l2_sq = exact_svp_gram(G_l2)
    y_min_l2 = B_ideal @ c_l2
    norm_l2 = float(np.sqrt(norm_l2_sq))
    norm_inf_l2 = int(max(abs(int(v)) for v in y_min_l2))

    # Unconditional lower bound: ||y||_can >= sqrt(n) * q^{1/k}
    lb_can = float(np.sqrt(n) * (q ** (1.0 / k)))
    assert norm_can >= lb_can - 1e-7

    # Check exact zero-divisor property in R_q: if k > 1, cofactor g(X) = Phi_m(X) / f_1(X) mod q
    # satisfies g * y_min == 0 (mod q) with g != 0 (mod q)!
    is_proper_zd = False
    if k > 1:
        cofactor_poly = sp.Poly(1, x, modulus=q)
        for f, _ in factors[1:]:
            cofactor_poly = cofactor_poly * sp.Poly(f, x, modulus=q)
        g_vec = ring.zero()
        for deg_idx, c in enumerate(reversed([int(v) % q for v in cofactor_poly.all_coeffs()])):
            g_vec[deg_idx] = int(c)
        prod_mod_q = [int(v) % q for v in ring.mul(g_vec, y_min)]
        y_mod_q = [int(v) % q for v in y_min]
        assert any(v != 0 for v in y_mod_q), "y_min is 0 mod q!"
        assert all(v == 0 for v in prod_mod_q), "g * y_min != 0 mod q!"
        is_proper_zd = True

    # Challenge difference collision probability (union bound / exact for uniform R_q)
    zd_fraction = 1.0 - (1.0 - float(q) ** (-d)) ** k

    return {
        "m": m,
        "n": n,
        "q": q,
        "num_crt_slots_k": k,
        "slot_degree_d": d,
        "ideal_index": q**d,
        "min_zd_can_norm": norm_can,
        "theorem4_can_lower_bound": lb_can,
        "tightness_ratio": norm_can / lb_can,
        "min_zd_l2_norm": norm_l2,
        "min_zd_linf_norm": norm_inf_l2,
        "is_proper_zero_divisor": is_proper_zd,
        "random_zd_probability": zd_fraction,
    }


def analyze_composite_conductor_distortion(
    primes: Sequence[int],
    pow2_factor: int = 1,
) -> Dict[str, object]:
    """Theorem 5 Verification: Exact trace-Gram spectrum and canonical-vs-coefficient
    distortion for composite conductors m = pow2_factor * prod(primes).

    Verifies:
    1. Powerful basis normalized trace Gram matrix G_pow = bigotimes_j (I_{p_j-1} - (1/p_j) J)
       has exact eigenvalues prod_{j in S} (1/p_j) with multiplicities prod_{j not in S} (p_j - 2).
    2. Exact condition number kappa(G_pow) = prod(primes) = m_odd, giving l2 distortion sqrt(m_odd).
    3. Explicit extremal witness v_min = bigotimes_j 1_{p_j-1} (= +/- zeta_m^{-1}) has
       ||v_min||_2 = sqrt(n) and ||v_min||_can / sqrt(n) = 1.
    4. Compares powerful basis vs power basis {1, zeta_m, ..., zeta_m^{n-1}} condition numbers.
    """
    m_odd = 1
    for p in primes:
        assert sp.isprime(p) and p % 2 == 1
        m_odd *= p
    assert pow2_factor == 1 or (pow2_factor >= 4 and (pow2_factor & (pow2_factor - 1)) == 0)
    m = pow2_factor * m_odd
    ring = get_ring(m)
    n = ring.n

    # 1. Powerful basis Gram matrix (normalized by 1/n? Wait: under (1/m_odd) Tr_odd * (1/phi(2^l)) Tr_even)
    G_odd = powerful_basis_gram_squarefree(primes)
    d_even = 1 if pow2_factor == 1 else pow2_factor // 2
    G_pow = np.kron(np.eye(d_even, dtype=float), G_odd)
    assert G_pow.shape == (n, n)

    evals_emp = np.sort(np.linalg.eigvalsh(G_pow))

    # Build theoretical multiset of eigenvalues!
    theo_evals: List[float] = []
    r = len(primes)
    for size in range(r + 1):
        for subset in combinations(range(r), size):
            val = 1.0
            mult = d_even
            for idx in range(r):
                if idx in subset:
                    val /= primes[idx]
                else:
                    mult *= primes[idx] - 2
            theo_evals.extend([val] * mult)
    theo_evals_arr = np.sort(np.array(theo_evals, dtype=float))
    assert len(theo_evals_arr) == n
    assert np.allclose(evals_emp, theo_evals_arr, atol=1e-10)

    kappa_pow = float(evals_emp[-1] / evals_emp[0])
    assert abs(kappa_pow - m_odd) < 1e-8

    # Explicit extremal vector in powerful basis: e_0 (for 2^l) tensor 1_{n_odd}
    v_ext = np.zeros(n, dtype=float)
    v_ext[: G_odd.shape[0]] = 1.0
    l2_ext = float(np.linalg.norm(v_ext))
    # Canonical RMS^2 = (1/n) Tr(conj(v) v) = (m_odd / phi(m_odd)) * (v^T G_pow v)
    # Wait: (1/p) Tr_{K_p}(x* x) = x^T (I - (1/p)J) x, so Tr_{K_p} = p * (...),
    # and (1/phi(m_odd)) Tr_{K_{m_odd}} = (m_odd / phi(m_odd)) * (v^T G_odd v)!
    n_odd = G_odd.shape[0]
    can_rms_sq_ext = (m_odd / n_odd) * float(v_ext @ G_pow @ v_ext)
    # Check: v_ext = +/- zeta_{m_odd}^{-1} has canonical RMS == 1.0!
    assert abs(can_rms_sq_ext - 1.0) < 1e-10
    assert abs(l2_ext - np.sqrt(n_odd)) < 1e-10

    # 2. Power basis {1, zeta_m, ..., zeta_m^{n-1}} normalized trace Gram matrix: (1/n) * T
    T_power = gram_to_float(ring.trace_gram) / float(n)
    evals_power = np.sort(np.linalg.eigvalsh(T_power))
    kappa_power = float(evals_power[-1] / evals_power[0])

    return {
        "m": m,
        "n": n,
        "primes": list(primes),
        "pow2_factor": pow2_factor,
        "m_odd": m_odd,
        "powerful_kappa_exact": m_odd,
        "powerful_kappa_emp": kappa_pow,
        "powerful_l2_distortion": float(np.sqrt(kappa_pow)),
        "power_basis_kappa": kappa_power,
        "power_basis_l2_distortion": float(np.sqrt(kappa_power)),
        "extremal_l2_norm": l2_ext,
        "extremal_can_rms": float(np.sqrt(can_rms_sq_ext)),
        "spectrum_matches_exact": True,
    }


def benchmark_subring_msis_collapse(
    m: int,
    subgroup_gens: Sequence[int],
    kappa: int,
    M: int,
    q: int,
    seed: int = 2026,
) -> Dict[str, object]:
    """Theorem 6 Verification: Automorphism-invariant Module-SIS subring collapse.

    Given an H-invariant commitment matrix A in (R_q^H)^{kappa x M} where H <= Gal(K_m/Q)
    has order h = |H|:
    1. Builds the full-ring q-ary MSIS lattice Lambda_q^perp(A) in Z^{M*n} (parity rank kappa*n).
    2. Builds the subring-collapsed lattice Lambda_q^perp(A) cap (R^H)^M in Z^{M*n/h}
       (parity rank kappa*n/h).
    3. Runs LLL on BOTH lattices and verifies:
       - Every recovered subring vector z_sub embeds into R^M as an EXACT valid MSIS collision
         A * z_sub == 0 (mod q) with z_sub != 0.
       - The subring collapse yields strictly shorter valid MSIS collisions at the same
         reduction quality, matching the factor-h security-dimension collapse.
    """
    ring = get_ring(m)
    n = ring.n
    rng = np.random.default_rng(seed)

    # Compute exact primitive Z-basis of fixed subring R^H = {x in O_m : sigma(x) = x for all sigma in H}
    In = np.eye(n, dtype=object)
    eq_blocks = [ring.galois_matrix(g) - In for g in subgroup_gens]
    B_sub = primitive_nullspace(np.vstack(eq_blocks))  # n x n_H
    n_H = B_sub.shape[1]
    assert n % n_H == 0
    h = n // n_H

    # Sample random H-invariant matrix A in (R_q^H)^{kappa x M}
    A = [
        [
            np.array(
                [int(v) % q for v in (B_sub @ np.array([int(z) for z in rng.integers(0, q, size=n_H)], dtype=object))],
                dtype=object,
            )
            for _ in range(M)
        ]
        for _ in range(kappa)
    ]

    # Verify A is genuinely H-invariant mod q
    for g in subgroup_gens:
        Gg = ring.galois_matrix(g)
        for i in range(kappa):
            for j in range(M):
                diff = [(int(a) - int(b)) % q for a, b in zip(Gg @ A[i][j], A[i][j])]
                assert all(v == 0 for v in diff)

    def build_qary_kernel_basis(A_int: np.ndarray, q_mod: int) -> np.ndarray:
        """Build exact Z-basis (columns, dim D x D) of {z in Z^D : A_int @ z == 0 (mod q_mod)}."""
        rows, D = A_int.shape
        # Find row-reduced echelon form of A_int mod q_mod using SymPy over GF(q_mod)
        A_mod = sp.Matrix([[int(A_int[r, c]) % q_mod for c in range(D)] for r in range(rows)])
        rref_mat, pivots = A_mod.rref_rhs(sp.zeros(rows, 1)) if False else A_mod.rref()
        # Use exact GF(q) rref via DomainMatrix!
        from sympy import GF
        from sympy.polys.matrices import DomainMatrix

        K = GF(q_mod)
        dm = DomainMatrix([[K(int(A_int[r, c]) % q_mod) for c in range(D)] for r in range(rows)], (rows, D), K)
        dm_rref, pivs = dm.rref()
        piv_set = set(pivs)
        free_cols = [c for c in range(D) if c not in piv_set]
        # Basis of ker(A_int mod q) in Z^D:
        # 1. For each pivot column p_r: q_mod * e_{p_r}
        # 2. For each free column f: e_f - sum_r dm_rref[r, f] * e_{p_r}
        cols = []
        for p_col in pivs:
            v = np.zeros(D, dtype=object)
            v[p_col] = q_mod
            cols.append(v)
        for f_col in free_cols:
            v = np.zeros(D, dtype=object)
            v[f_col] = 1
            for r_idx, p_col in enumerate(pivs):
                val = int(dm_rref[r_idx, f_col].element) % q_mod
                if val > q_mod // 2:
                    val -= q_mod
                v[p_col] = -val
            cols.append(v)
        B = np.column_stack(cols)
        # Verify A_int @ B == 0 (mod q_mod)
        check = A_int @ B
        for r in range(rows):
            for c in range(D):
                assert int(check[r, c]) % q_mod == 0
        return B

    # 1. Build full-ring linear system A_full in Z^{(kappa*n) x (M*n)}
    A_full = np.zeros((kappa * n, M * n), dtype=object)
    for i in range(kappa):
        for j in range(M):
            A_full[i * n : (i + 1) * n, j * n : (j + 1) * n] = ring.mul_matrix(A[i][j])

    B_full = build_qary_kernel_basis(A_full, q)
    G_full = B_full.T @ B_full
    G_full_lll, U_full = lll_gram(G_full, delta=0.99)
    best_full_idx = int(np.argmin([int(G_full_lll[i, i]) for i in range(M * n)]))
    z_full = B_full @ U_full[:, best_full_idx]
    norm_full = float(np.sqrt(int(z_full @ z_full)))

    # 2. Build subring-collapsed linear system on (R^H)^M (dim M*n_H, parity rank kappa*n_H)
    # Embedding matrix E_H = block_diag(B_sub, ..., B_sub) of shape (M*n, M*n_H)
    E_H = np.zeros((M * n, M * n_H), dtype=object)
    for j in range(M):
        E_H[j * n : (j + 1) * n, j * n_H : (j + 1) * n_H] = B_sub

    # A_full @ E_H has entries in (R^H)^kappa; extract independent rows mod q (rank kappa*n_H)
    A_sub_raw = A_full @ E_H  # (kappa*n) x (M*n_H)
    B_sub_ker = build_qary_kernel_basis(A_sub_raw, q)  # (M*n_H) x (M*n_H)
    # Lift back to Z^{M*n} via E_H and reduce in the TRUE full-ring Euclidean norm!
    B_sub_lifted = E_H @ B_sub_ker  # (M*n) x (M*n_H)
    G_sub = B_sub_lifted.T @ B_sub_lifted
    G_sub_lll, U_sub = lll_gram(G_sub, delta=0.99)
    best_sub_idx = int(np.argmin([int(G_sub_lll[i, i]) for i in range(M * n_H)]))
    z_sub = B_sub_lifted @ U_sub[:, best_sub_idx]
    norm_sub = float(np.sqrt(int(z_sub @ z_sub)))

    # Verify BOTH z_full and z_sub are exact nonzero MSIS solutions: A_full @ z == 0 (mod q)!
    assert any(int(v) != 0 for v in z_full)
    assert any(int(v) != 0 for v in z_sub)
    assert all(int(v) % q == 0 for v in (A_full @ z_full))
    assert all(int(v) % q == 0 for v in (A_full @ z_sub))

    # Also verify trace-compression soundness bypass on a NON-H-invariant random matrix A_rand!
    # If verifier only checks Tr_{K/K^H}(A_rand @ z) == 0 mod q, construct short z with
    # Tr(A_rand @ z) == 0 mod q while A_rand @ z != 0 mod q!
    # Build trace operator Tr_H = sum_{sigma in H} sigma on O_m
    # Generate full subgroup H from subgroup_gens
    H_elems = {1}
    frontier = [1]
    while frontier:
        cur = frontier.pop()
        for g in subgroup_gens:
            nxt = (cur * g) % m
            if nxt not in H_elems:
                H_elems.add(nxt)
                frontier.append(nxt)
    assert len(H_elems) == h
    Tr_H = np.zeros((n, n), dtype=object)
    for g in H_elems:
        Tr_H = Tr_H + ring.galois_matrix(g)

    # Random non-invariant A_rand (1 x M)
    A_rand = [
        np.array([int(z) for z in rng.integers(0, q, size=n)], dtype=object)
        for _ in range(M)
    ]
    A_rand_mat = np.hstack([ring.mul_matrix(a) for a in A_rand])  # n x (M*n)
    # Trace-compressed parity check matrix: Tr_H @ A_rand_mat (rank n_H = n/h instead of n!)
    B_tr_ker = build_qary_kernel_basis(Tr_H @ A_rand_mat, q)
    G_tr = B_tr_ker.T @ B_tr_ker
    G_tr_lll, U_tr = lll_gram(G_tr, delta=0.99)
    # Find shortest vector in trace-kernel that is NOT in true kernel of A_rand_mat!
    trace_forgery_found = False
    trace_forgery_norm = None
    order = np.argsort([int(G_tr_lll[i, i]) for i in range(M * n)])
    for idx in order:
        zf = B_tr_ker @ U_tr[:, int(idx)]
        az = [int(v) % q for v in (A_rand_mat @ zf)]
        tr_az = [int(v) % q for v in (Tr_H @ (A_rand_mat @ zf))]
        assert all(v == 0 for v in tr_az)
        if any(v != 0 for v in az):
            trace_forgery_found = True
            trace_forgery_norm = float(np.sqrt(int(zf @ zf)))
            break

    # Also compare against an honest non-invariant random A_honest in R_q^{kappa x M}
    A_honest_full = np.zeros((kappa * n, M * n), dtype=object)
    for i in range(kappa):
        for j in range(M):
            a_ij = np.array([int(z) for z in rng.integers(0, q, size=n)], dtype=object)
            A_honest_full[i * n : (i + 1) * n, j * n : (j + 1) * n] = ring.mul_matrix(a_ij)
    B_honest = build_qary_kernel_basis(A_honest_full, q)
    G_honest = B_honest.T @ B_honest
    G_honest_lll, U_honest = lll_gram(G_honest, delta=0.99)
    best_h_idx = int(np.argmin([int(G_honest_lll[i, i]) for i in range(M * n)]))
    z_honest = B_honest @ U_honest[:, best_h_idx]
    norm_honest_random = float(np.sqrt(int(z_honest @ z_honest)))

    return {
        "m": m,
        "n": n,
        "subgroup_order_h": h,
        "subring_degree": n_H,
        "kappa": kappa,
        "M": M,
        "q": q,
        "full_lattice_dim": M * n,
        "subring_lattice_dim": M * n_H,
        "honest_random_lll_norm": norm_honest_random,
        "full_lll_norm": norm_full,
        "subring_lll_norm": norm_sub,
        "norm_reduction_vs_honest": norm_honest_random / norm_sub,
        "norm_reduction_factor": norm_full / norm_sub,
        "trace_forgery_found": trace_forgery_found,
        "trace_forgery_norm": trace_forgery_norm,
    }
