"""Live synthetic toy-prime Cornacchia / KLPT signing and secret-ideal recovery.

Implements:
1. Exact Cornacchia's algorithm for x^2 + y^2 = M' with full Euclidean quotient
   and step-count instrumentation, verifying Brillhart's exact palindromic
   convergent identity:
       M'/r_0 = [q_1, ..., q_h, q_h, ..., q_1]  (h = s + 1)
       U_h = prod_{k=1}^{s+1} [[q_k, 1], [1, 0]] = [[P_h, P_{h-1}], [Q_h, Q_{h-1}]]
       => x = P_h,  y = P_{h-1},  M' = P_h^2 + P_{h-1}^2,  r_0 = P_h Q_h + P_{h-1} Q_{h-1}.
2. Exact RepresentInteger_O0(M), IdealModConstraint(J, gamma), StrongApproximation,
   and end-to-end SigningKLPT producing a power-of-2 norm equivalent ideal
       K = J * (beta_bar / N_J) = O_0 * beta_bar + O_0 * 2^(e0 + e1)
   with beta = gamma * mu in J.
3. Exact 5-line Algebraic Secret-Ideal Recovery Theorem:
   Given public (K, e0, e1) and recovered gamma (from ONLY ONE Cornacchia call in
   RepresentInteger_O0 -- without needing to leak StrongApproximation!):
       K'      = (1 / 2^e0) * (K * gamma) = J * mu_bar
       M_ideal = K' + O_0 * 2^e1          = (J + O_0 * mu) * mu_bar = O_0 * mu_bar
   4D LLL + Fincke-Pohst on M_ideal yields v = u * mu_bar (u in O_0^x = {+-1, +-i}),
   recovering J = (1 / 2^e1) * (K' * v_bar) * u (at most 2 candidates {J, J*i},
   uniquely verified!).
4. Partial Cornacchia GCD / Step-Count Leakage Attack Models:
   - Model L1: Step count s + quotient bit-lengths b_k = floor(log2(q_k))
   - Model L2: Step count s + partial quotients with m missing/unknown positions
   - Model L3: Quantitative Shannon entropy / mutual information leakage of scalar
     step count s and bit-length profiles across synthetic signing ensembles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy

from .quaternion import (
    LeftO0Ideal,
    Quat,
    _sqrt_mod_prime,
    o0_basis,
    sample_random_left_o0_ideal,
)


# ---------------------------------------------------------------------------
# 1. Exact Cornacchia's Algorithm + Palindromic Convergent Reconstruction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CornacchiaTrace:
    """Full exact execution trace of Cornacchia's algorithm on x^2 + y^2 = M_prime."""

    M_prime: int
    r0: int
    x: int
    y: int
    step_count_s: int                # Stopping step index where r_s <= floor(sqrt(M'))
    quotients_loop: Tuple[int, ...]  # (q_1, ..., q_s) executed inside the stopping loop
    q_final: int                     # q_{s+1} = r_{s-1} // r_s completing half-palindrome
    full_half_quotients: Tuple[int, ...]  # (q_1, ..., q_s, q_{s+1}), length h = s + 1
    bit_lengths_loop: Tuple[int, ...]     # floor(log2(q_k)) for k = 1..s

    def to_dict(self) -> Dict:
        return asdict(self)


def convergent_matrix_from_quotients(quotients: Sequence[int]) -> Tuple[int, int, int, int]:
    """Compute U_h = prod_{k=1}^h [[q_k, 1], [1, 0]] = [[P_h, P_{h-1}], [Q_h, Q_{h-1}]].

    Returns (P_h, P_{h-1}, Q_h, Q_{h-1}).
    """
    p_prev, p_curr = 0, 1
    q_prev, q_curr = 1, 0
    # Start with identity: [[1, 0], [0, 1]] -> P_0=1, P_{-1}=0, Q_0=0, Q_{-1}=1
    p_prev, p_curr = 0, 1
    q_prev, q_curr = 1, 0
    for q in quotients:
        p_next = q * p_curr + p_prev
        q_next = q * q_curr + q_prev
        p_prev, p_curr = p_curr, p_next
        q_prev, q_curr = q_curr, q_next
    return p_curr, p_prev, q_curr, q_prev


def cornacchia_solve_prime(M_prime: int) -> Optional[CornacchiaTrace]:
    """Solve x^2 + y^2 = M_prime via Cornacchia's algorithm for prime M_prime = 1 (mod 4).

    Returns CornacchiaTrace with full GCD quotient and step-count instrumentation,
    or None if M_prime is not prime = 1 (mod 4).
    """
    if M_prime < 5 or (M_prime & 3) != 1 or not sympy.isprime(M_prime):
        return None
    r0 = _sqrt_mod_prime(M_prime - 1, M_prime)
    if r0 > M_prime // 2:
        r0 = M_prime - r0

    bound = math.isqrt(M_prime)
    r_prev = M_prime
    r_curr = r0
    quotients: List[int] = []

    while r_curr > bound:
        q_k, r_next = divmod(r_prev, r_curr)
        quotients.append(q_k)
        r_prev, r_curr = r_curr, r_next

    x = r_curr
    rem = M_prime - x * x
    y = math.isqrt(rem)
    if y * y != rem:
        return None

    # The very next quotient completes Brillhart's exact half-palindrome!
    q_final = r_prev // r_curr
    half_qs = tuple(quotients) + (q_final,)
    bit_lens = tuple(q.bit_length() - 1 for q in quotients)

    return CornacchiaTrace(
        M_prime=M_prime,
        r0=r0,
        x=x,
        y=y,
        step_count_s=len(quotients),
        quotients_loop=tuple(quotients),
        q_final=q_final,
        full_half_quotients=half_qs,
        bit_lengths_loop=bit_lens,
    )


def reconstruct_xy_from_half_quotients(half_qs: Sequence[int]) -> Tuple[int, int, int, int]:
    """From Brillhart half-palindrome (q_1, ..., q_h), directly reconstruct
    (x, y, M_prime, r0) with ZERO prior knowledge of M_prime or r0!
    """
    P_h, P_hm1, Q_h, Q_hm1 = convergent_matrix_from_quotients(half_qs)
    x = P_h
    y = P_hm1
    M_prime = x * x + y * y
    r0 = P_h * Q_h + P_hm1 * Q_hm1
    return x, y, M_prime, r0


# ---------------------------------------------------------------------------
# 2. Exact RepresentInteger_O0, IdealModConstraint, StrongApproximation, SigningKLPT
# ---------------------------------------------------------------------------

@dataclass
class RepresentIntegerResult:
    gamma: Quat
    M: int
    z: int
    t: int
    trace: CornacchiaTrace
    attempts: int


def represent_integer_o0(
    p: int,
    M: int,
    rng: np.random.Generator,
    max_attempts: int = 20000,
) -> RepresentIntegerResult:
    """Exact RepresentInteger_O0(M): find gamma = (x + y*i + z*j + t*k)/2 in O_0
    with Nrd(gamma) = M, using Cornacchia's algorithm on M' = 4*M - p*(z^2 + t^2).

    Because p = 3 (mod 4), M' = 4*M - p*(z^2 + t^2) = z^2 + t^2 (mod 4).
    Choosing z, t of opposite parity enforces M' = 1 (mod 4); when M' is prime,
    Cornacchia finds x^2 + y^2 = M' with x, y of opposite parity, and orienting
    x = t (mod 2), y = z (mod 2) guarantees gamma in O_0!
    """
    max_zt2 = (4 * M) // p
    bound_z = math.isqrt(max_zt2)
    if bound_z < 1:
        raise ValueError(f"M={M} too small for p={p} (4M/p = {max_zt2})")

    for attempt in range(1, max_attempts + 1):
        z = int(rng.integers(-bound_z, bound_z + 1))
        rem_t2 = max_zt2 - z * z
        if rem_t2 <= 0:
            continue
        bt = math.isqrt(rem_t2)
        t = int(rng.integers(-bt, bt + 1))
        if ((z + t) & 1) == 0:
            # Flip parity of t so z + t is odd => M' = 1 (mod 4)
            t = t + 1 if t < bt else t - 1
            if z * z + t * t >= max_zt2:
                continue
        if z == 0 and t == 0:
            continue
        M_prime = 4 * M - p * (z * z + t * t)
        if M_prime < 5 or (M_prime & 3) != 1:
            continue
        tr = cornacchia_solve_prime(M_prime)
        if tr is None:
            continue
        x, y = tr.x, tr.y
        # Orient (x, y) so x = t (mod 2) and y = z (mod 2) -> guarantees gamma in O_0
        if (x & 1) != (t & 1):
            x, y = y, x
        gamma = Quat(x, y, z, t, 2, p)
        assert gamma.is_in_o0() and gamma.nrd_int() == M
        return RepresentIntegerResult(gamma=gamma, M=M, z=z, t=t, trace=tr, attempts=attempt)
    raise RuntimeError(f"RepresentInteger_O0 failed after {max_attempts} attempts for M={M}, p={p}")


def _solve_mod_constraint(J: LeftO0Ideal, gamma: Quat) -> Tuple[int, int]:
    """Find nonzero (C, D) mod N_J such that gamma * (C*j + D*k) in J.

    Since J is a left O_0-ideal of odd prime norm N_J and N_J | Nrd(gamma)
    (with gamma not in N_J * O_0), the linear map (C, D) -> gamma*(C*j + D*k)
    mod J has a nontrivial kernel over F_{N_J} (unless gamma*j, gamma*k both
    miss J, in which case we fall back to checking a general shift).
    """
    p = J.p
    N = J.norm
    j_q = Quat(0, 0, 1, 0, 1, p)
    k_q = Quat(0, 0, 0, 1, 1, p)

    v1 = (gamma * j_q).to_o0_coords()
    v2 = (gamma * k_q).to_o0_coords()
    assert v1 is not None and v2 is not None

    # Build 6x4 matrix [H_J; v1; v2] mod N; wait: find linear constraints defining J/N*O_0!
    # J.hnf mod N has rank 2 over F_N (since det(H) = N^2 and N is prime, H has two pivots
    # equal to 1 and two pivots equal to N!).
    # Extract the 2-row basis of J mod N and compute its 2-row left nullspace over F_N.
    H_mod = [[x % N for x in row] for row in J.hnf]
    # Reduce rows of H_mod to RREF over F_N
    rref_rows = _rref_mod_prime(H_mod, N)
    assert len(rref_rows) == 2, f"Expected dim-2 subspace J/N*O_0, got {len(rref_rows)}"

    # Test if v1 in rowspace -> C=1, D=0
    if _in_rowspace_mod_prime(v1, rref_rows, N):
        return (1, 0)
    if _in_rowspace_mod_prime(v2, rref_rows, N):
        return (0, 1)

    # Otherwise solve C*v1 + D*v2 in rowspace(rref_rows) with D = 1:
    # Stack rref_rows (2 rows) + v1 (1 row) + v2 (1 row) -> compute nullspace!
    # Simpler: compute nullspace basis (2 vectors w_0, w_1 in F_N^4) orthogonal to rref_rows
    null_vecs = _nullspace_mod_prime(rref_rows, 4, N)
    assert len(null_vecs) == 2
    # Constraint: for each w in null_vecs, C*(w.v1) + D*(w.v2) = 0 (mod N)
    a11 = sum(w * x for w, x in zip(null_vecs[0], v1)) % N
    a12 = sum(w * x for w, x in zip(null_vecs[0], v2)) % N
    a21 = sum(w * x for w, x in zip(null_vecs[1], v1)) % N
    a22 = sum(w * x for w, x in zip(null_vecs[1], v2)) % N
    det = (a11 * a22 - a12 * a21) % N
    if det != 0:
        raise ValueError("No nonzero (C, D) with gamma*(C*j + D*k) in J (gamma*j, gamma*k independent mod J)")
    if a11 != 0 or a12 != 0:
        C = (-a12) % N
        D = a11 % N
    else:
        C = (-a22) % N
        D = a21 % N
    g = math.gcd(C, D)
    if g > 1:
        C //= g
        D //= g
    # Verify exact membership!
    test_mu = Quat(0, 0, C, D, 1, p)
    assert J.contains(gamma * test_mu), "IdealModConstraint verification failed!"
    return (C, D)


def _rref_mod_prime(mat: List[List[int]], mod: int) -> List[List[int]]:
    M = [[x % mod for x in row] for row in mat]
    nrows = len(M)
    ncols = len(M[0])
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, nrows):
            if M[i][c] % mod != 0:
                piv = i
                break
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c], mod - 2, mod)
        M[r] = [(x * inv) % mod for x in M[r]]
        for i in range(nrows):
            if i != r and M[i][c] != 0:
                fac = M[i][c]
                M[i] = [(M[i][j] - fac * M[r][j]) % mod for j in range(ncols)]
        r += 1
    return [row for row in M if any(x != 0 for x in row)]


def _in_rowspace_mod_prime(vec: Sequence[int], rref: List[List[int]], mod: int) -> bool:
    v = [x % mod for x in vec]
    for row in rref:
        piv = next(j for j, x in enumerate(row) if x != 0)
        if v[piv] != 0:
            fac = v[piv]
            v = [(v[j] - fac * row[j]) % mod for j in range(len(v))]
    return all(x == 0 for x in v)


def _nullspace_mod_prime(rref: List[List[int]], ncols: int, mod: int) -> List[List[int]]:
    piv_cols = [next(j for j, x in enumerate(row) if x != 0) for row in rref]
    free_cols = [c for c in range(ncols) if c not in piv_cols]
    basis = []
    for fc in free_cols:
        vec = [0] * ncols
        vec[fc] = 1
        for row, pc in zip(rref, piv_cols):
            vec[pc] = (-row[fc]) % mod
        basis.append(vec)
    return basis


def strong_approximation(
    p: int,
    N_J: int,
    C: int,
    D: int,
    e1: int,
    rng: np.random.Generator,
    max_attempts: int = 20000,
) -> Tuple[Quat, CornacchiaTrace]:
    """Exact KLPT StrongApproximation:
    Find mu = N_J*(x1 + y1*i) + (lam*C + N_J*z1)*j + (lam*D + N_J*t1)*k in O_0
    with Nrd(mu) = 2^e1 and mu = lam*(C*j + D*k) (mod N_J * O_0).
    """
    target = 1 << e1
    mu0_norm = (p * (C * C + D * D)) % N_J
    if mu0_norm == 0:
        raise ValueError("mu0 has norm 0 mod N_J")

    rhs_lam2 = (target * pow(mu0_norm, N_J - 2, N_J)) % N_J
    if pow(rhs_lam2, (N_J - 1) // 2, N_J) != 1:
        raise ValueError("2^e1 / Nrd(mu0) is not a quadratic residue mod N_J (adjust e1 by +1)")
    lam = _sqrt_mod_prime(rhs_lam2, N_J)

    c0 = (lam * C) % N_J
    d0 = (lam * D) % N_J
    # Linear congruence mod N_J for (z1, t1):
    # 2*p*(c0*z1 + d0*t1) = (target - p*(c0^2 + d0^2)) / N_J (mod N_J)
    diff0 = target - p * (c0 * c0 + d0 * d0)
    assert diff0 % N_J == 0
    rhs_lin = ((diff0 // N_J) * pow((2 * p) % N_J, N_J - 2, N_J)) % N_J

    # Pick which coordinate to solve linearly
    solve_z = (c0 % N_J) != 0
    inv_coeff = pow(c0 % N_J, N_J - 2, N_J) if solve_z else pow(d0 % N_J, N_J - 2, N_J)

    # Bound on |c0 + N_J*z1|, |d0 + N_J*t1| < sqrt(target / p)
    max_coord = math.isqrt(target // p)
    max_step = max(2, max_coord // N_J)

    for _ in range(max_attempts):
        if solve_z:
            t1 = int(rng.integers(-max_step, max_step + 1))
            z1_mod = ((rhs_lin - d0 * t1) * inv_coeff) % N_J
            # Shift z1 by k * N_J to keep |c0 + N_J*z1| small
            k_max = max(1, max_step // N_J + 1)
            k_shift = int(rng.integers(-k_max, k_max + 1))
            z1 = z1_mod + k_shift * N_J
            # Center around 0
            if c0 + N_J * z1 > max_coord:
                z1 -= N_J
        else:
            z1 = int(rng.integers(-max_step, max_step + 1))
            t1_mod = ((rhs_lin - c0 * z1) * inv_coeff) % N_J
            k_max = max(1, max_step // N_J + 1)
            k_shift = int(rng.integers(-k_max, k_max + 1))
            t1 = t1_mod + k_shift * N_J

        Z = c0 + N_J * z1
        T = d0 + N_J * t1
        rem = target - p * (Z * Z + T * T)
        if rem <= 0:
            continue
        assert rem % (N_J * N_J) == 0
        M_sa = rem // (N_J * N_J)
        if M_sa < 5 or (M_sa & 3) != 1:
            continue
        tr = cornacchia_solve_prime(M_sa)
        if tr is None:
            continue
        mu = Quat(N_J * tr.x, N_J * tr.y, Z, T, 1, p)
        assert mu.is_in_o0() and mu.nrd_int() == target
        return mu, tr

    raise RuntimeError(f"StrongApproximation failed after {max_attempts} attempts (N_J={N_J}, e1={e1})")


@dataclass
class SigningKLPTInstance:
    """Complete live synthetic toy-prime SigningKLPT execution record."""

    p: int
    secret_ideal_J: LeftO0Ideal
    public_response_ideal_K: LeftO0Ideal
    e0: int
    e1: int
    gamma: Quat
    mu: Quat
    beta: Quat
    rep_int_result: RepresentIntegerResult
    strong_approx_trace: CornacchiaTrace


def run_signing_klpt(
    p: int,
    J: LeftO0Ideal,
    rng: np.random.Generator,
    e0_slack_bits: int = 8,
    e1_slack_bits: int = 8,
) -> SigningKLPTInstance:
    """Execute end-to-end toy-prime SigningKLPT on secret left O_0-ideal J of odd prime norm N_J."""
    N_J = J.norm
    # Choose e0 so 4 * N_J * 2^e0 / p >= 2^e0_slack_bits (keeps z, t small!)
    e0 = max(4, math.ceil(math.log2(p / max(1, N_J))) + e0_slack_bits - 2)
    M = N_J * (1 << e0)

    # Loop until gamma yields a valid (C, D) with mu0_norm != 0 mod N_J
    for _ in range(50):
        rep = represent_integer_o0(p, M, rng)
        gamma = rep.gamma
        try:
            C, D = _solve_mod_constraint(J, gamma)
        except ValueError:
            continue
        mu0_norm = (p * (C * C + D * D)) % N_J
        if mu0_norm == 0:
            continue

        # Choose e1 so 2^e1 > p * N_J^3 * 2^e1_slack_bits and 2^e1 / mu0_norm is QR mod N_J
        e1_base = math.ceil(math.log2(p) + 3.0 * math.log2(N_J)) + e1_slack_bits
        e1 = None
        for cand_e1 in [e1_base, e1_base + 1]:
            rhs = ((1 << cand_e1) * pow(mu0_norm, N_J - 2, N_J)) % N_J
            if pow(rhs, (N_J - 1) // 2, N_J) == 1:
                e1 = cand_e1
                break
        if e1 is None:
            continue

        try:
            mu, sa_trace = strong_approximation(p, N_J, C, D, e1, rng)
        except RuntimeError:
            continue

        beta = gamma * mu
        assert J.contains(beta), "KLPT beta not in J!"
        assert beta.nrd_int() == N_J * (1 << (e0 + e1))

        # Equivalent response ideal K = J * (beta_bar / N_J) of norm 2^(e0 + e1)
        K = J.right_mul_quat_checked(beta.conj(), div_by=N_J)
        assert K.norm == (1 << (e0 + e1))
        # Verify K == O_0 * beta_bar + O_0 * 2^(e0 + e1)
        K_gen = LeftO0Ideal.from_alpha_and_norm(p, beta.conj(), 1 << (e0 + e1))
        assert K == K_gen

        return SigningKLPTInstance(
            p=p,
            secret_ideal_J=J,
            public_response_ideal_K=K,
            e0=e0,
            e1=e1,
            gamma=gamma,
            mu=mu,
            beta=beta,
            rep_int_result=rep,
            strong_approx_trace=sa_trace,
        )

    raise RuntimeError(f"SigningKLPT failed to find valid (gamma, mu) for p={p}, N_J={N_J}")


# ---------------------------------------------------------------------------
# 3. Exact 5-Line Algebraic Secret-Ideal Recovery from gamma + Public K
# ---------------------------------------------------------------------------

def recover_secret_ideal_from_gamma(
    K: LeftO0Ideal,
    gamma: Quat,
    e0: int,
    e1: int,
) -> List[LeftO0Ideal]:
    """Exact algebraic recovery of secret ideal J from ONLY (public K, leaked gamma, e0, e1).

    Proof:
      1. K' = (1 / 2^e0) * (K * gamma) = J * mu_bar  (fails integrality if gamma is wrong!).
      2. M_ideal = K' + O_0 * 2^e1 = (J + O_0 * mu) * mu_bar = O_0 * mu_bar
         (since gcd(N_J, 2^e1) = 1 => J + O_0 * mu = O_0).
      3. 4D LLL + Fincke-Pohst on M_ideal extracts shortest nonzero vector v = u * mu_bar
         of exact norm 2^e1 (u in O_0^x = {+-1, +-i}).
      4. J_cand = (1 / 2^e1) * (K' * v_bar) * u_try for u_try in {1, i} recovers the
         EXACT secret ideal J (at most 2 right-unit-equivalent candidates {J, J*i}).
    """
    p = K.p
    # Step 1: K' = (1 / 2^e0) * (K * gamma)
    K_prime = K.right_mul_quat(gamma, div_by=(1 << e0))
    if K_prime is None:
        return []

    # Step 2: M_ideal = K' + O_0 * 2^e1
    target_2e1 = 1 << e1
    O0_2e1 = LeftO0Ideal.from_generators(p, [Quat.from_int(target_2e1, p)])
    M_ideal = K_prime + O0_2e1
    if M_ideal.norm != target_2e1:
        return []

    # Step 3: Shortest vector of M_ideal has norm 2^e1
    min_norm, short_vecs = M_ideal.shortest_vectors(max_norm=target_2e1)
    if min_norm != target_2e1 or not short_vecs:
        return []

    v = short_vecs[0]  # v = u * mu_bar for some u in {+-1, +-i}
    # Step 4: K' * v^(-1) = (J * mu_bar) * (mu * u_bar / 2^e1) = J * u_bar
    # Multiply on the right by unit in {1, i} (since +-1 preserves ideal)
    candidates: List[LeftO0Ideal] = []
    seen = set()
    units = [Quat(1, 0, 0, 0, 1, p), Quat(0, 1, 0, 0, 1, p)]
    for u_fix in units:
        # J_cand = (1 / 2^e1) * (K' * (v.conj() * u_fix))
        J_cand = K_prime.right_mul_quat(v.conj() * u_fix, div_by=target_2e1)
        if J_cand is not None and J_cand not in seen:
            # Verify K == J_cand * beta_cand_bar / N_J
            mu_cand = v.conj() * u_fix  # wait: v = u * mu_bar => v_bar = mu * u_bar => mu = v_bar * u
            beta_cand = gamma * mu_cand
            if J_cand.contains(beta_cand):
                seen.add(J_cand)
                candidates.append(J_cand)
    return candidates


# ---------------------------------------------------------------------------
# 4. Partial Cornacchia GCD / Step-Count Leakage Solvers (Models L1, L2, L3)
# ---------------------------------------------------------------------------

def _enumerate_candidates_from_bit_lengths(
    bit_lengths_loop: Sequence[int],
    q_final_max: int = 8,
    max_candidates: int = 200000,
) -> List[Tuple[int, int, int]]:
    """Model L1 solver: enumerate all (x, y, M_prime) matching step count s and
    quotient bit-lengths b_k = floor(log2(q_k)) for k = 1..s (and small q_{s+1} <= q_final_max).

    Uses incremental matrix multiplication U_k = U_{k-1} * [[q_k, 1], [1, 0]].
    Note: for q_1, since r_0 < M'/2, q_1 >= 2 ALWAYS (so if b_1 == 1, q_1 in {2, 3}).
    """
    s = len(bit_lengths_loop)
    out: List[Tuple[int, int, int]] = []

    def dfs(idx: int, p_prev: int, p_curr: int) -> None:
        if len(out) >= max_candidates:
            return
        if idx == s:
            for qf in range(1, q_final_max + 1):
                x = qf * p_curr + p_prev
                y = p_curr
                out.append((x, y, x * x + y * y))
                if len(out) >= max_candidates:
                    return
            return
        b = bit_lengths_loop[idx]
        lo = 1 << b
        hi = (1 << (b + 1)) - 1
        if idx == 0:
            lo = max(lo, 2)  # q_1 >= 2 always since r_0 < M'/2
        for q in range(lo, hi + 1):
            dfs(idx + 1, p_curr, q * p_curr + p_prev)

    dfs(0, 0, 1)
    return out


def _enumerate_candidates_with_missing_quotients(
    quotients_loop: Sequence[int],
    missing_indices: Sequence[int],
    q_max_missing: int = 12,
    q_final_max: int = 8,
    max_candidates: int = 200000,
) -> List[Tuple[int, int, int]]:
    """Model L2 solver: attacker knows step count s and all quotients EXCEPT at
    `missing_indices` (bounded by q_max_missing) and `q_final` (bounded by q_final_max).
    """
    missing_set = set(missing_indices)
    s = len(quotients_loop)
    out: List[Tuple[int, int, int]] = []

    def dfs(idx: int, p_prev: int, p_curr: int) -> None:
        if len(out) >= max_candidates:
            return
        if idx == s:
            for qf in range(1, q_final_max + 1):
                x = qf * p_curr + p_prev
                y = p_curr
                out.append((x, y, x * x + y * y))
                if len(out) >= max_candidates:
                    return
            return
        if idx in missing_set:
            lo = 2 if idx == 0 else 1
            for q in range(lo, q_max_missing + 1):
                dfs(idx + 1, p_curr, q * p_curr + p_prev)
        else:
            q = quotients_loop[idx]
            dfs(idx + 1, p_curr, q * p_curr + p_prev)

    dfs(0, 0, 1)
    return out


@dataclass
class AttackRecoveryReport:
    model_name: str
    p: int
    true_N_J: int
    step_count_s: int
    raw_xy_candidates: int
    mod_filter_survivors: int
    integrality_survivors: int
    recovered_ideals_count: int
    exact_secret_recovered: bool
    recovered_gamma_exact: bool


def attack_signing_klpt_from_partial_leakage(
    inst: SigningKLPTInstance,
    xy_candidates: Sequence[Tuple[int, int, int]],
    model_name: str,
    zt_radius: int = 24,
) -> AttackRecoveryReport:
    """Full end-to-end key-recovery pipeline from candidate (x, y, M') pairs:
      1. Modular congruence filter: M' + p*(z^2 + t^2) == 0 (mod 2^(e0 + 2))
      2. Prime odd norm check: N_J = (M' + p*(z^2 + t^2)) / (4 * 2^e0)
      3. Algebraic integrality filter: K' = (1 / 2^e0) * (K * gamma) in O_0
      4. Principal ideal extraction: M_ideal = K' + O_0 * 2^e1 = O_0 * mu_bar -> J!
    """
    p = inst.p
    K = inst.public_response_ideal_K
    e0 = inst.e0
    e1 = inst.e1
    mod_2 = 1 << (e0 + 2)

    # Precompute small (z, t) pairs grouped by (p*(z^2+t^2)) mod 2^(e0+2)!
    # Enforces z + t odd (so M' = 1 mod 4).
    zt_by_rem: Dict[int, List[Tuple[int, int]]] = {}
    for z in range(-zt_radius, zt_radius + 1):
        for t in range(-zt_radius, zt_radius + 1):
            if ((z + t) & 1) == 0 or (z == 0 and t == 0):
                continue
            rem = (-(p * (z * z + t * t))) % mod_2
            zt_by_rem.setdefault(rem, []).append((z, t))

    mod_survivors = 0
    integ_survivors = 0
    recovered_ideals: List[LeftO0Ideal] = []
    seen_ideals = set()
    gamma_exact = False

    for x, y, M_prime in xy_candidates:
        if (M_prime & 3) != 1:
            continue
        rem_key = M_prime % mod_2
        zt_list = zt_by_rem.get(rem_key)
        if not zt_list:
            continue

        for z, t in zt_list:
            num = M_prime + p * (z * z + t * t)
            if (num % mod_2) != 0:
                continue
            N_cand = num // mod_2
            if N_cand < 3 or (N_cand & 1) == 0:
                continue
            mod_survivors += 1

            # Orient (x, y) so x = t (mod 2), y = z (mod 2); test signs (x, +-y)
            # Note: (-x, -y) with (-z, -t) is -gamma (already covered by +-z, +-t)
            ox, oy = (x, y) if (x & 1) == (t & 1) else (y, x)
            for sx, sy in [(ox, oy), (ox, -oy), (-ox, oy), (-ox, -oy)]:
                gamma_cand = Quat(sx, sy, z, t, 2, p)
                # Fast integrality check K * gamma_cand in 2^e0 * O_0
                K_prime = K.right_mul_quat(gamma_cand, div_by=(1 << e0))
                if K_prime is None:
                    continue
                integ_survivors += 1
                ideals = recover_secret_ideal_from_gamma(K, gamma_cand, e0, e1)
                if ideals:
                    if gamma_cand == inst.gamma or gamma_cand == -inst.gamma:
                        gamma_exact = True
                    for J_c in ideals:
                        if J_c not in seen_ideals:
                            seen_ideals.add(J_c)
                            recovered_ideals.append(J_c)

    exact_secret = inst.secret_ideal_J in seen_ideals
    return AttackRecoveryReport(
        model_name=model_name,
        p=p,
        true_N_J=inst.secret_ideal_J.norm,
        step_count_s=inst.rep_int_result.trace.step_count_s,
        raw_xy_candidates=len(xy_candidates),
        mod_filter_survivors=mod_survivors,
        integrality_survivors=integ_survivors,
        recovered_ideals_count=len(recovered_ideals),
        exact_secret_recovered=exact_secret,
        recovered_gamma_exact=gamma_exact,
    )


def measure_cornacchia_leakage_entropy(
    M_bits: int = 20,
    n_primes: int = 1500,
    seed: int = 1337,
) -> Dict[str, float]:
    """Model L3: Empirical Shannon entropy & mutual information analysis of
    Cornacchia GCD side-channel observables across primes M' = 1 (mod 4) of size ~2^M_bits.

    Measures:
    - H(M') = log2(n_primes)
    - I(M'; s): bits leaked by scalar step count s alone
    - I(M'; (b_1, ..., b_s)): bits leaked by step count + quotient bit-lengths
    - H(M' | b_1..b_s): remaining conditional entropy (bits) before modular/algebraic filter!
    - Gauss-Kuzmin empirical frequency of q_k = 1 (theory: log2(4/3) = 0.4150)
    """
    rng = np.random.default_rng(seed)
    lo = 1 << (M_bits - 1)
    hi = (1 << M_bits) - 1

    traces: List[CornacchiaTrace] = []
    seen = set()
    while len(traces) < n_primes:
        cand = int(rng.integers(lo, hi)) | 1
        if (cand & 3) != 1 or cand in seen:
            continue
        tr = cornacchia_solve_prime(cand)
        if tr is not None:
            seen.add(cand)
            traces.append(tr)

    N = len(traces)
    H_M = math.log2(N)

    # Distribution of scalar step count s
    s_counts: Dict[int, int] = {}
    bl_counts: Dict[Tuple[int, ...], int] = {}
    q_total = 0
    q_eq_1 = 0
    q_le_3 = 0
    for tr in traces:
        s_counts[tr.step_count_s] = s_counts.get(tr.step_count_s, 0) + 1
        bl_counts[tr.bit_lengths_loop] = bl_counts.get(tr.bit_lengths_loop, 0) + 1
        for q in tr.quotients_loop:
            q_total += 1
            if q == 1:
                q_eq_1 += 1
            if q <= 3:
                q_le_3 += 1

    def entropy_of_counts(counts: Dict) -> float:
        ent = 0.0
        for c in counts.values():
            prob = c / N
            ent -= prob * math.log2(prob)
        return ent

    # Since M' is uniform over N distinct primes and observable f(M') is deterministic:
    # I(M'; f(M')) = H(f(M')) and H(M' | f(M')) = H(M') - H(f(M'))!
    I_step_count = entropy_of_counts(s_counts)
    I_bit_lengths = entropy_of_counts(bl_counts)
    H_rem_bit_lengths = H_M - I_bit_lengths
    mean_s = float(np.mean([tr.step_count_s for tr in traces]))
    std_s = float(np.std([tr.step_count_s for tr in traces]))

    return {
        "M_bits": float(M_bits),
        "n_primes": float(N),
        "H_M_bits": H_M,
        "I_step_count_bits": I_step_count,
        "I_bit_lengths_bits": I_bit_lengths,
        "H_remaining_given_bit_lengths_bits": H_rem_bit_lengths,
        "fraction_entropy_leaked_by_bit_lengths": I_bit_lengths / H_M,
        "mean_step_count_s": mean_s,
        "std_step_count_s": std_s,
        "empirical_frac_q_eq_1": q_eq_1 / max(1, q_total),
        "gauss_kuzmin_theory_q_eq_1": math.log2(4.0 / 3.0),
        "empirical_frac_q_le_3": q_le_3 / max(1, q_total),
        "gauss_kuzmin_theory_q_le_3": math.log2(16.0 / 10.0),  # Wait: sum_{k=1}^3 log2((k+1)^2/(k(k+2))) = log2(2*4/5) = log2(1.6) = 0.6781
    }
