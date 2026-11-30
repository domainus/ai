"""Module 5: Lattice-Folding NTT Soundness & Exact Subring-Projected LLL Zero-Divisor Analysis
for LatticeFold, LatticeFold+, LaBRADOR, and Greyhound.

Proves and live-verifies:
  - Theorem 4A (Exact CRT Zero-Divisor Probability & Folding Extraction Soundness Bound):
      In R_q = Z_q[X]/(X^d + 1) splitting into k irreducible factors of degree d/k:
      Pr[c_1 - c_2 is a zero-divisor] = 1 - (1 - q^{-d/k})^k ~ k * q^{-d/k} for large challenge sets.
      Single-challenge fully-splitting NTT (k = 64) caps soundness at 25.0 bits (BabyBear) and
      58.0 bits (Goldilocks) without parallel repetition or splitting restriction!
  - Theorem 4B (Exact Parseval+AM-GM & Subring-Projected LLL Zero-Divisor Extraction):
      1. Every nonzero zero-divisor y in <X^{d/k} - r_j, q> satisfies:
           ||y||_2 >= q^{1/k}   and   ||y||_inf >= (1/sqrt(k)) * q^{1/k} (Lyubashevsky-Seiler exact!).
      2. Shortest zero-divisors live in the k-dimensional stride-(d/k) subring lattice
           L_0 = { a in Z^k : sum_{i=0}^{k-1} a_i r_j^i == 0 mod q } of covolume q,
         yielding a sqrt(d/k) norm reduction & massive speedup over naive d-dimensional LLL!
      3. At k = 2 (q = 5 mod 8, LaBRADOR/Greyhound), Fermat's Two-Square Theorem q = a^2 + b^2
         yields an EXACT zero-divisor a + b*X^{d/2} achieving ||c||_2 = sqrt(q) = q^{1/2} EXACTLY!
  - Live LLL Zero-Divisor Extraction across k = 2, 4, 8, 16, 32, 64 on BOTH BabyBear-class (31b)
    and Goldilocks-class (64b) primes (including ACTUAL BabyBear and ACTUAL Goldilocks!).
  - Live Monte Carlo Ternary Challenge-Set Collision Verification confirming Theorem 4A!
  - Exact MSIS + Soundness-Extraction Audit for LaBRADOR, Greyhound, LatticeFold, LatticeFold+!
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np
import sympy as sp

from research.zk_algebraic_cryptanalysis.ao_ciphers import PRIME_BABYBEAR, PRIME_GOLDILOCKS


# =============================================================================
# Fast Exact Integer LLL (SymPy exact for small k; float64-GS integer LLL for k <= 64)
# =============================================================================

def _lll_reduce_exact_fraction(basis_in: list[list[int]], delta_num: int = 99, delta_den: int = 100) -> list[list[int]]:
    """100% exact arbitrary-precision rational LLL (zero floating-point error)."""
    from fractions import Fraction

    n = len(basis_in)
    m = len(basis_in[0])
    basis = [list(row) for row in basis_in]
    delta = Fraction(delta_num, delta_den)

    def recompute_gs(start: int, B_star: list[list[Fraction]], mu: list[list[Fraction]], B_norm2: list[Fraction]) -> None:
        for i in range(start, n):
            vi = [Fraction(x) for x in basis[i]]
            vo = list(vi)
            for j in range(i):
                if B_norm2[j] != 0:
                    mu[i][j] = sum(vi[c] * B_star[j][c] for c in range(m)) / B_norm2[j]
                    mij = mu[i][j]
                    if mij != 0:
                        for c in range(m):
                            vo[c] -= mij * B_star[j][c]
                else:
                    mu[i][j] = Fraction(0)
            B_star[i] = vo
            B_norm2[i] = sum(x * x for x in vo)

    B_star = [[Fraction(0)] * m for _ in range(n)]
    mu = [[Fraction(0)] * n for _ in range(n)]
    B_norm2 = [Fraction(0)] * n
    recompute_gs(0, B_star, mu, B_norm2)

    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            m_kj = mu[k][j]
            if abs(m_kj) > Fraction(1, 2):
                q_int = int(round(float(m_kj)))
                # Exact rounding check for large fractions
                if abs(m_kj - q_int) > Fraction(1, 2):
                    q_int = (m_kj.numerator + m_kj.denominator // 2) // m_kj.denominator
                if q_int != 0:
                    for c in range(m):
                        basis[k][c] -= q_int * basis[j][c]
                    for l in range(j):
                        mu[k][l] -= q_int * mu[j][l]
                    mu[k][j] -= q_int
        if B_norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * B_norm2[k - 1]:
            k += 1
        else:
            basis[k], basis[k - 1] = basis[k - 1], basis[k]
            recompute_gs(max(0, k - 1), B_star, mu, B_norm2)
            k = max(k - 1, 1)
    return basis


def _lll_reduce_integer_fast(B_in: np.ndarray, delta: float = 0.99) -> list[list[int]]:
    """Exact integer LLL reduction preserving exact Z-basis unimodularity!

    - For dimension n <= 16: uses 100% exact rational Fraction LLL (immune to 64-bit
      precision loss and immune to SymPy ddm_lll assertion quirks!).
    - For dimension 16 < n <= 64: runs 2-stage LLL (stage 1 brings 64-bit entries down to
      small integers using exact integer row ops + stabilized Gram-Schmidt; stage 2 finishes
      with delta=0.99 once entries fit comfortably inside float64 exact precision).
    """
    basis = [[int(x) for x in row] for row in B_in]
    n = len(basis)
    m = len(basis[0])
    if n <= 16:
        return _lll_reduce_exact_fraction(basis, 99, 100)

    def _run_float_pass(rows: list[list[int]], pass_delta: float, max_iters: int = 80000) -> list[list[int]]:
        B_star = np.zeros((n, m), dtype=np.float64)
        mu = np.zeros((n, n), dtype=np.float64)
        B_norm2 = np.zeros(n, dtype=np.float64)

        def refresh_from(start: int) -> None:
            for i in range(start, n):
                vi = np.array([float(x) for x in rows[i]], dtype=np.float64)
                vo = vi.copy()
                for j in range(i):
                    if B_norm2[j] > 1e-30:
                        mu[i, j] = float(np.dot(vi, B_star[j])) / B_norm2[j]
                        vo -= mu[i, j] * B_star[j]
                    else:
                        mu[i, j] = 0.0
                B_star[i] = vo
                B_norm2[i] = float(np.dot(vo, vo))

        refresh_from(0)
        k = 1
        iters = 0
        while k < n and iters < max_iters:
            iters += 1
            changed = False
            for j in range(k - 1, -1, -1):
                if abs(mu[k, j]) > 0.5:
                    q_int = int(round(mu[k, j]))
                    if q_int != 0:
                        bk = rows[k]
                        bj = rows[j]
                        for c in range(m):
                            bk[c] -= q_int * bj[c]
                        for l in range(j):
                            mu[k, l] -= q_int * mu[j, l]
                        mu[k, j] -= q_int
                        changed = True
            if changed:
                refresh_from(k)
            if B_norm2[k] >= (pass_delta - mu[k, k - 1] ** 2) * B_norm2[k - 1]:
                k += 1
            else:
                rows[k], rows[k - 1] = rows[k - 1], rows[k]
                refresh_from(max(0, k - 1))
                k = max(k - 1, 1)
        return rows

    # Three passes ensure complete convergence even when initial entries are 64-bit Goldilocks!
    basis = _run_float_pass(basis, 0.55)
    basis = _run_float_pass(basis, 0.75)
    basis = _run_float_pass(basis, delta)
    return basis


# =============================================================================
# Exact Cyclotomic Splitting Prime Selector & Root Finder
# =============================================================================

def find_prime_with_exact_splitting(log2_target: int, k: int, d: int = 64) -> int:
    """Find a prime q near 2^{log2_target} such that X^d + 1 splits into EXACTLY `k`
    irreducible factors of degree d/k mod q (requiring q == 2k + 1 mod 4k when k < d,
    or 2d | (q - 1) when k == d!)."""
    assert (k & (k - 1)) == 0 and k <= d and k >= 2
    if k == d:
        if log2_target == 31:
            return PRIME_BABYBEAR  # 128 | (q - 1) exact!
        if log2_target == 64:
            return PRIME_GOLDILOCKS  # 128 | (q - 1) exact!
        step = 2 * d
        base = ((1 << log2_target) // step) * step + 1
        q = base
        while not sp.isprime(q):
            q -= step
        return int(q)

    # For k < d: exact condition for X^d + 1 to split into k irreducible factors of degree d/k
    # over F_q is q == 2k + 1 (mod 4k) (Lyubashevsky-Seiler EUROCRYPT 2018 Lemma 2.1)!
    mod = 4 * k
    rem = 2 * k + 1
    start = ((1 << log2_target) // mod) * mod + rem
    if start >= (1 << log2_target):
        start -= mod
    q = start
    while q > 2:
        if sp.isprime(q):
            assert q % mod == rem
            return int(q)
        q -= mod
    raise RuntimeError(f"No prime found for log2={log2_target}, k={k}")


def find_primitive_2k_root(q: int, k: int) -> int:
    """Find r_0 in F_q with r_0^k == -1 (mod q) (exact primitive 2k-th root of unity!)."""
    assert (q - 1) % (2 * k) == 0, f"2k={2*k} does not divide q-1={q-1}"
    exp = (q - 1) // (2 * k)
    for g in range(2, 10000):
        r = pow(g, exp, q)
        if pow(r, k, q) == q - 1:
            return int(r)
    raise RuntimeError(f"No primitive {2*k}-th root found mod {q}")


def extract_shortest_zero_divisor_lll(d: int, q: int, k: int) -> dict:
    """Theorem 4B Live Subring-Projected LLL Zero-Divisor Extraction!

    Constructs the k-dimensional stride-(d/k) subring ideal lattice
        L_0 = { (a_0, ..., a_{k-1}) in Z^k : sum_{i=0}^{k-1} a_i r_0^i == 0 (mod q) }
    of covolume q, reduces it via exact integer LLL, embeds the shortest nonzero vector
    into R_q = Z_q[X]/(X^d + 1) as c(X) = sum_{i=0}^{k-1} a_i X^{i*(d/k)}, and verifies:
      1. c(X) != 0 (mod q)
      2. c(X) == 0 (mod X^{d/k} - r_0, q)  (EXACT non-invertible zero-divisor!)
      3. ||c||_2 >= q^{1/k}  and  ||c||_inf >= (1/sqrt(k)) * q^{1/k}  (Lyubashevsky-Seiler exact!)
    """
    r0 = find_primitive_2k_root(q, k)
    stride = d // k

    # Build k x k basis of L_0: row 0 = [q, 0, ..., 0], row i = [centered(-r0^i mod q), 0, ..., 1, ..., 0]
    B = np.zeros((k, k), dtype=object)
    B[0, 0] = q
    half_q = q // 2
    for i in range(1, k):
        v = (-pow(r0, i, q)) % q
        if v > half_q:
            v -= q
        B[i, 0] = v
        B[i, i] = 1

    red = _lll_reduce_integer_fast(B)

    # Select shortest nonzero (mod q) vector in reduced basis
    best_a: list[int] | None = None
    best_l2_sq: int | None = None
    for row in red:
        if any(val % q != 0 for val in row):
            l2_sq = sum(val * val for val in row)
            if best_l2_sq is None or l2_sq < best_l2_sq:
                best_l2_sq = l2_sq
                best_a = row
    assert best_a is not None and best_l2_sq is not None

    # Exact verification: sum a_i * r0^i == 0 (mod q)
    eval_mod_q = sum(best_a[i] * pow(r0, i, q) for i in range(k)) % q
    assert eval_mod_q == 0, f"Zero-divisor check failed: eval={eval_mod_q}"

    # Embed into R_q = Z_q[X]/(X^d + 1)
    c_poly = [0] * d
    for i, coeff in enumerate(best_a):
        c_poly[i * stride] = coeff

    # Exact polynomial remainder check: c(X) mod (X^{d/k} - r_0, q) == 0!
    rem_poly = [0] * stride
    for deg_idx, coeff in enumerate(c_poly):
        if coeff != 0:
            q_pow, rem_idx = divmod(deg_idx, stride)
            rem_poly[rem_idx] = (rem_poly[rem_idx] + coeff * pow(r0, q_pow, q)) % q
    assert all(v == 0 for v in rem_poly), f"Ideal membership failed: {rem_poly}"

    l2_norm = math.sqrt(best_l2_sq)
    linf_norm = max(abs(x) for x in best_a)
    hamming_wt = sum(1 for x in best_a if x != 0)
    is_ternary = (linf_norm <= 1)

    # Exact theoretical bounds (Theorem 4B)
    r_inv_l2 = q ** (1.0 / k)
    r_inv_ls_linf = r_inv_l2 / math.sqrt(k)
    gh_subring_l2 = math.sqrt(k / (2.0 * math.pi * math.e)) * r_inv_l2
    gh_naive_d_l2 = math.sqrt(d / (2.0 * math.pi * math.e)) * r_inv_l2

    # Verify our lower bounds NEVER fail!
    assert l2_norm >= r_inv_l2 - 1e-6, f"Parseval bound violated: {l2_norm} < {r_inv_l2}"
    assert linf_norm >= r_inv_ls_linf - 1e-6, f"LS bound violated: {linf_norm} < {r_inv_ls_linf}"

    # Exact CRT zero-divisor probabilities
    log2_q = math.log2(q)
    deg_fac = d // k
    # log2(1 - (1 - q^{-deg_fac})^k)
    slot_bits = deg_fac * log2_q
    if slot_bits > 50.0:
        log2_p_zd = math.log2(k) - slot_bits
    else:
        p_slot = 2.0 ** (-slot_bits)
        p_zd = 1.0 - (1.0 - p_slot) ** k
        log2_p_zd = math.log2(p_zd) if p_zd > 0 else -math.inf

    # Parallel repetitions needed for >= 128-bit single-step folding soundness
    soundness_per_step_bits = -log2_p_zd
    par_reps_128 = max(1, math.ceil(128.0 / soundness_per_step_bits))

    return {
        "ring_d": d,
        "modulus_q": str(q),
        "log2_q": round(log2_q, 3),
        "splitting_k": k,
        "factor_degree": deg_fac,
        "primitive_2k_root": str(r0),
        "ls_R_inv_linf": round(r_inv_ls_linf, 4),
        "parseval_R_inv_l2": round(r_inv_l2, 4),
        "gh_subring_l2": round(gh_subring_l2, 4),
        "gh_naive_full_d_l2": round(gh_naive_d_l2, 4),
        "extracted_l2_norm": round(l2_norm, 4),
        "extracted_linf_norm": int(linf_norm),
        "extracted_hamming_weight": hamming_wt,
        "is_ternary_zero_divisor": is_ternary,
        "tightness_ratio_l2_over_bound": round(l2_norm / r_inv_l2, 4),
        "single_slot_collision_bits": round(slot_bits, 2),
        "full_ring_zd_prob_log2": round(log2_p_zd, 2),
        "parallel_reps_for_128b_soundness": par_reps_128,
        "guaranteed_ternary_diff_invertible": (r_inv_ls_linf > 2.0),
        "subring_coeffs_sample": best_a[: min(16, len(best_a))],
        "verified_zero_divisor": True,
    }


def run_splitting_sweep_experiments() -> dict:
    """Run live subring-projected LLL zero-divisor extraction across k = 2, 4, 8, 16, 32, 64
    for BOTH BabyBear-class (31-bit) and Goldilocks-class (64-bit) primes at d = 64!"""
    ks = [2, 4, 8, 16, 32, 64]
    babybear_sweep = []
    goldilocks_sweep = []
    for k in ks:
        q31 = find_prime_with_exact_splitting(31, k, d=64)
        babybear_sweep.append(extract_shortest_zero_divisor_lll(64, q31, k))
        q64 = find_prime_with_exact_splitting(64, k, d=64)
        goldilocks_sweep.append(extract_shortest_zero_divisor_lll(64, q64, k))
    return {
        "babybear_31b_d64_sweep": babybear_sweep,
        "goldilocks_64b_d64_sweep": goldilocks_sweep,
    }


def run_live_challenge_collision_verification(n_pairs: int = 8000, seed: int = 2026) -> list[dict]:
    """Live Monte Carlo verification of Theorem 4A on ternary challenge differences c_1 - c_2
    in Z_q[X]/(X^16 + 1) across k = 2, 4, 8, 16!

    Uses small primes near q ~ 100..300 so zero-divisor events occur frequently enough at k = 16
    (and k = 8) to directly match the empirical collision rate against 1 - (1 - q^{-d/k})^k!
    """
    d = 16
    rng = np.random.default_rng(seed)
    # Pick explicit small primes for d = 16:
    #   k = 16: q = 257 (32 | 256 -> 16 linear factors, P_zd = 1 - (1 - 1/257)^16 = 6.046%!)
    #   k = 8:  q = 113? Wait: 113 mod 32 = 17 = 2*8 + 1 -> exact k = 8 factors of deg 2!
    #           P_zd = 1 - (1 - 1/113^2)^8 = 0.0626%
    #   k = 4:  q = 233 (233 mod 16 = 9 = 2*4 + 1 -> exact k = 4 factors of deg 4!)
    #   k = 2:  q = 229 (229 mod 8 = 5 -> exact k = 2 factors of deg 8!)
    cases = [
        (2, 229),
        (4, 233),
        (8, 113),
        (16, 257),
    ]
    rows = []
    for k, q in cases:
        r0 = find_primitive_2k_root(q, k)
        # All k distinct primitive 2k-th roots: r_j = r0^{2j+1} mod q (j = 0..k-1)
        roots = [pow(r0, 2 * j + 1, q) for j in range(k)]
        assert len(set(roots)) == k
        stride = d // k

        # Precompute Vandermonde power table for each root: r_j^0 .. r_j^{k-1} mod q
        vander = np.array([[pow(rj, i, q) for i in range(k)] for rj in roots], dtype=np.int64)  # k x k

        # Sample n_pairs pairs of nonzero ternary challenges c1, c2 in {-1, 0, 1}^d (c1 != c2)
        c1 = rng.integers(-1, 2, size=(n_pairs, d), dtype=np.int64)
        c2 = rng.integers(-1, 2, size=(n_pairs, d), dtype=np.int64)
        diff = c1 - c2  # entries in {-2, -1, 0, 1, 2}
        nonzero_mask = np.any(diff != 0, axis=1)
        diff = diff[nonzero_mask]
        n_eff = diff.shape[0]

        # Check CRT zero-divisor condition: diff(X) == 0 mod (X^stride - r_j, q) for ANY j in 0..k-1!
        # Reshape diff to (n_eff, k, stride) -> index (p_idx, i, s) corresponds to coeff of X^{i*stride + s}
        # Evaluating X^stride = r_j gives sum_{i=0}^{k-1} diff[:, i, s] * r_j^i == 0 mod q FOR ALL s=0..stride-1!
        diff_3d = diff.reshape(n_eff, k, stride)
        # Compute evals[p_idx, j, s] = sum_i diff_3d[p_idx, i, s] * vander[j, i] mod q
        evals = np.einsum("nis,ji->njs", diff_3d, vander) % q  # (n_eff, k, stride)
        slot_zero = np.all(evals == 0, axis=2)                 # (n_eff, k): True if slot j vanishes
        is_zd = np.any(slot_zero, axis=1)                      # (n_eff,): True if ANY slot vanishes
        emp_count = int(np.sum(is_zd))
        emp_prob = emp_count / n_eff

        theo_prob = 1.0 - (1.0 - (q ** (-stride))) ** k
        r_inv = (q ** (1.0 / k)) / math.sqrt(k)
        rows.append({
            "ring_d": d,
            "modulus_q": q,
            "splitting_k": k,
            "factor_degree": stride,
            "ls_R_inv_linf": round(r_inv, 4),
            "guaranteed_invertible_for_ternary_diff": (r_inv > 2.0),
            "pairs_tested": n_eff,
            "empirical_zero_divisors": emp_count,
            "empirical_zd_prob": round(emp_prob, 6),
            "theoretical_crt_zd_prob": round(theo_prob, 6),
        })
    return rows


# =============================================================================
# Deployed Lattice-Folding Protocols: MSIS + Challenge-Soundness Unified Audit
# =============================================================================

def delta_bkz(beta: int) -> float:
    """Chen-Nguyen / Albrecht root Hermite factor delta_0(beta)."""
    if beta <= 50:
        return 1.01219
    return ((math.pi * beta) ** (1.0 / beta) * beta / (2.0 * math.pi * math.e)) ** (1.0 / (2.0 * (beta - 1.0)))


def msis_l2_bkz_beta(n_rows: int, log2_q: float, log2_beta_sis: float) -> tuple[int, int]:
    """Exact l2-MSIS BKZ blocksize beta and optimal lattice dimension m_opt."""
    ln_q = log2_q * math.log(2.0)
    ln_b = log2_beta_sis * math.log(2.0)
    lo, hi = 50, 2500
    best_m = 2 * n_rows
    while lo < hi:
        mid = (lo + hi) // 2
        ln_dl = math.log(delta_bkz(mid))
        m_opt = max(n_rows + 1, int(round(math.sqrt(n_rows * ln_q / ln_dl))))
        ln_shortest = m_opt * ln_dl + (n_rows / m_opt) * ln_q
        if ln_shortest <= ln_b:
            hi = mid
            best_m = m_opt
        else:
            lo = mid + 1
    return lo, best_m


@dataclass(frozen=True)
class LatticeFoldingProtocol:
    name: str
    ring_d: int
    log2_q: float
    kappa: int
    log2_beta_sis: float
    k_factors: int
    challenge_linf_diff_max: int  # max ||c1 - c2||_inf
    notes: str


DEPLOYED_LATTICE_FOLDING: list[LatticeFoldingProtocol] = [
    LatticeFoldingProtocol(
        "LaBRADOR (base, kappa=16, k=2)", 64, 32.0, 16, 22.0, 2, 4,
        "Beullens-Seiler CRYPTO 2023: q=5 mod 8 -> k=2, R_inv=46,341 >> 4."
    ),
    LatticeFoldingProtocol(
        "LaBRADOR (tight, kappa=15, k=2)", 64, 32.0, 15, 23.0, 2, 4,
        "Tight recursive norm bound beta_SIS=2^23 on kappa=15."
    ),
    LatticeFoldingProtocol(
        "Greyhound PCS (kappa=16, k=2)", 64, 32.0, 16, 22.5, 2, 4,
        "Nguyen-Seiler CRYPTO 2024: k=2 partial splitting, R_inv=46,341."
    ),
    LatticeFoldingProtocol(
        "LatticeFold Goldilocks (naive k=64)", 64, 64.0, 16, 36.0, 64, 2,
        "Boneh-Chen 2024 naive full NTT (128|(q-1)): R_inv=0.25<1, single-challenge soundness=58b!"
    ),
    LatticeFoldingProtocol(
        "LatticeFold+ Goldilocks (hardened k=16)", 64, 64.0, 16, 36.0, 16, 2,
        "Partially-splitting 64-bit prime (q=33 mod 64 -> k=16): R_inv=4.0>2, 252b soundness, 16-way NTT!"
    ),
    LatticeFoldingProtocol(
        "LatticeFold BabyBear (naive k=64)", 64, 30.907, 16, 22.0, 64, 2,
        "Naive BabyBear full NTT (128|(q-1)): R_inv=0.175<1, single-challenge soundness ONLY 24.9b!"
    ),
    LatticeFoldingProtocol(
        "LatticeFold BabyBear-class (hardened k=8)", 64, 31.0, 16, 22.0, 8, 2,
        "Partially-splitting 31-bit prime (q=17 mod 32 -> k=8): R_inv=5.15>2, 245b soundness, 8-way NTT!"
    ),
]


def evaluate_deployed_lattice_folding_protocols() -> list[dict]:
    """Compute unified MSIS (classical & quantum Core-SVP) + Challenge-Set Soundness margins."""
    rows = []
    for p in DEPLOYED_LATTICE_FOLDING:
        n_rows = p.kappa * p.ring_d
        beta, m_opt = msis_l2_bkz_beta(n_rows, p.log2_q, p.log2_beta_sis)
        # Core-SVP classical (BDGL16 0.292*beta) and quantum (Laarhoven 0.265*beta / CL21 0.257*beta)
        # plus conservative D4F shift (beta_d4f ~ beta - beta*ln(4/3)/ln(beta/(2*pi*e)))
        d4f = beta * math.log(4.0 / 3.0) / math.log(max(2.0, beta / (2.0 * math.pi * math.e)))
        beta_d4f = max(50.0, beta - d4f)
        msis_classical = 0.292 * beta
        msis_classical_d4f = 0.292 * beta_d4f
        msis_quantum_cl21 = 0.257 * beta

        # Exact Lyubashevsky-Seiler & CRT soundness bounds
        r_inv = (2.0 ** (p.log2_q / p.k_factors)) / math.sqrt(p.k_factors)
        deg_fac = p.ring_d // p.k_factors
        slot_bits = deg_fac * p.log2_q
        ring_soundness_bits = slot_bits - math.log2(p.k_factors)
        par_reps_128 = max(1, math.ceil(128.0 / ring_soundness_bits))

        # Overall effective single-challenge classical security = min(MSIS, soundness)
        eff_single_chal_bits = min(msis_classical, ring_soundness_bits)
        rows.append({
            "name": p.name,
            "ring_d": p.ring_d,
            "log2_q": p.log2_q,
            "kappa": p.kappa,
            "log2_beta_sis": p.log2_beta_sis,
            "k_factors": p.k_factors,
            "ls_R_inv_linf": round(r_inv, 3),
            "guaranteed_challenge_diff_invertible": (r_inv > p.challenge_linf_diff_max),
            "single_challenge_soundness_bits": round(ring_soundness_bits, 1),
            "parallel_reps_for_128b": par_reps_128,
            "msis_bkz_beta": beta,
            "msis_classical_core_svp": round(msis_classical, 1),
            "msis_classical_d4f": round(msis_classical_d4f, 1),
            "msis_quantum_cl21": round(msis_quantum_cl21, 1),
            "effective_single_challenge_bits": round(eff_single_chal_bits, 1),
            "status": (
                "SOUNDNESS COLLAPSE (NEEDS PARALLEL REPS OR SMALLER k)"
                if ring_soundness_bits < 100.0
                else ("TIGHT MSIS (<128b D4F)" if msis_classical_d4f < 120.0 else "SOUND & SECURE")
            ),
        })
    return rows


def run_all_lattice_ntt_experiments(save_json: bool = True) -> dict:
    sweeps = run_splitting_sweep_experiments()
    mc = run_live_challenge_collision_verification()
    protocols = evaluate_deployed_lattice_folding_protocols()
    bundle = {
        "splitting_lll_sweeps": sweeps,
        "live_ternary_challenge_collisions": mc,
        "deployed_lattice_folding_audit": protocols,
    }
    if save_json:
        out_path = Path("results/lattice_ntt_soundness.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(bundle, indent=2))
    return bundle


if __name__ == "__main__":
    res = run_all_lattice_ntt_experiments(save_json=True)
    for title, key in [
        ("BABYBEAR-CLASS (31-bit, d=64) LLL ZERO-DIVISOR SWEEP", "babybear_31b_d64_sweep"),
        ("GOLDILOCKS-CLASS (64-bit, d=64) LLL ZERO-DIVISOR SWEEP", "goldilocks_64b_d64_sweep"),
    ]:
        print("\n" + "=" * 116)
        print(title)
        print("=" * 116)
        print(
            f"{'k':>3s} | {'deg':>3s} | {'LS R_inv':>10s} | {'q^(1/k)':>10s} | {'LLL ||c||2':>10s} | "
            f"{'||c||inf':>8s} | {'wt':>3s} | {'Ratio':>6s} | {'log2 P_zd':>10s} | {'Reps128':>7s} | {'TernInv'}"
        )
        print("-" * 116)
        for r in res["splitting_lll_sweeps"][key]:
            print(
                f"{r['splitting_k']:>3d} | {r['factor_degree']:>3d} | {r['ls_R_inv_linf']:>10.3f} | "
                f"{r['parseval_R_inv_l2']:>10.3f} | {r['extracted_l2_norm']:>10.3f} | "
                f"{r['extracted_linf_norm']:>8d} | {r['extracted_hamming_weight']:>3d} | "
                f"{r['tightness_ratio_l2_over_bound']:>6.3f} | {r['full_ring_zd_prob_log2']:>10.2f} | "
                f"{r['parallel_reps_for_128b_soundness']:>7d} | {r['guaranteed_ternary_diff_invertible']}"
            )

    print("\n" + "=" * 100)
    print("LIVE MONTE CARLO TERNARY CHALLENGE COLLISION VERIFICATION (d=16)")
    print("=" * 100)
    for r in res["live_ternary_challenge_collisions"]:
        print(
            f"k={r['splitting_k']:>2d}, q={r['modulus_q']:>3d} (deg={r['factor_degree']:>2d}) | "
            f"LS R_inv={r['ls_R_inv_linf']:>7.3f} | emp_ZDs={r['empirical_zero_divisors']:>4d}/{r['pairs_tested']} "
            f"({r['empirical_zd_prob']*100:>6.3f}%) vs theory={r['theoretical_crt_zd_prob']*100:>6.3f}%"
        )

    print("\n" + "=" * 116)
    print("DEPLOYED LATTICE-FOLDING PROTOCOLS: UNIFIED MSIS + NTT SOUNDNESS AUDIT")
    print("=" * 116)
    for r in res["deployed_lattice_folding_audit"]:
        print(
            f"{r['name']:<41s} | k={r['k_factors']:>2d} | R_inv={r['ls_R_inv_linf']:>9.2f} | "
            f"Snd={r['single_challenge_soundness_bits']:>6.1f}b (x{r['parallel_reps_for_128b']}) | "
            f"MSIS={r['msis_classical_core_svp']:>5.1f}b (Q:{r['msis_quantum_cl21']:>5.1f}b) | {r['status']}"
        )
