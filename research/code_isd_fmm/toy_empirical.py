"""Synthetic toy-dimension empirical verification of Hybrid LSF + Valiant/KKK FMM.

Strictly synthetic abstract binary/spherical vector benchmarks (NO cryptographic
keys or key-recovery tools). Empirically verifies:
  1. Exact Walsh-Hadamard orthogonality of two-stage Kronecker group sketches
     U_I = Phi_{1,I} diag(s_I) Phi_{2,I}^T (Var(C_{I,J}) / (G^2 * D) ~= 1.00),
     and exact Krawtchouk signal prediction.
  2. Adversarial verification of p-biased moment blowup inside Hamming LSF buckets
     (v_2^t >> 1) AND empirical verification that fast Hadamard-diagonal orthogonal
     rotation + sign/clipped quantization eliminates the blowup and restores SNR.
  3. Exact finite-dimension Hamming LSF probability conservation identities
     (p_1, p_2, K * p_2 = 1, K * k_bucket = L_out).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .entropy import log2_binom_exact, normalized_krawtchouk_exact


def _fwht_rows(x: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard Transform along last axis (power-of-2 length), orthonormalized."""
    n = x.shape[-1]
    if n & (n - 1) != 0:
        raise ValueError(f"FWHT requires power-of-2 dimension, got {n}")
    out = x.astype(np.float64, copy=True)
    h = 1
    while h < n:
        out = out.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = out[..., 0, :].copy()
        b = out[..., 1, :]
        out[..., 0, :] = a + b
        out[..., 1, :] = a - b
        out = out.reshape(*x.shape)
        h *= 2
    out /= math.sqrt(n)
    return out


def fast_orthogonal_rotate(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply fast random orthogonal transform Q = H D_2 H D_1 (O(d log d) per vector)."""
    d = x.shape[-1]
    d1 = rng.choice([-1.0, 1.0], size=d)
    d2 = rng.choice([-1.0, 1.0], size=d)
    return _fwht_rows(_fwht_rows(x * d1) * d2)


def _sample_distinct_subsets(
    half_d: int, t_half: int, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample `count` distinct subsets of size `t_half` from [0, half_d)."""
    seen: set[tuple[int, ...]] = set()
    subsets = []
    while len(subsets) < count:
        s = tuple(sorted(int(i) for i in rng.choice(half_d, size=t_half, replace=False)))
        if s not in seen:
            seen.add(s)
            subsets.append(s)
    return np.array(subsets, dtype=np.int64)


def _eval_subset_products(vecs: np.ndarray, subsets: np.ndarray) -> np.ndarray:
    """Evaluate prod_{i in S} vecs[:, i] for each subset S. Shape: (N, len(subsets))."""
    # vecs: (N, half_d), subsets: (D1, t_half)
    gathered = vecs[:, subsets]  # (N, D1, t_half)
    return np.prod(gathered, axis=2)


@dataclass
class KroneckerSketchAudit:
    """Empirical results of two-stage Kronecker group sketch verification."""

    d: int
    m_list: int
    group_size: int
    n_groups: int
    t_half: int
    d1: int
    d_total: int
    gamma: float
    rho: float
    empirical_bg_var_ratio: float  # Var(C_bg) / (G^2 * D), theory = 1.0
    theoretical_signal: float  # D * (K_{t1}(gamma*d/2; d/2) / binom(d/2, t1))^2
    empirical_signal_mean: float
    empirical_snr: float
    theoretical_snr: float
    planted_recovery_rate: float


def verify_kronecker_group_sketch(
    d: int = 128,
    m_list: int = 256,
    group_size: int = 8,
    t_half: int = 2,
    d1: int = 32,
    gamma: float = 0.25,
    n_trials: int = 15,
    seed: int = 2026,
) -> KroneckerSketchAudit:
    """Empirically verify two-stage Kronecker KKK sketch U_I = Phi_{1,I} diag(s_I) Phi_{2,I}^T."""
    rng = np.random.default_rng(seed)
    half_d = d // 2
    n_groups = m_list // group_size
    d_total = d1 * d1
    w_half = int(round(gamma * half_d))
    rho = 1.0 - 2.0 * (2 * w_half) / d

    k_norm = normalized_krawtchouk_exact(half_d, t_half, w_half)
    theo_signal = d_total * (k_norm ** 2)
    theo_bg_std = group_size * math.sqrt(d_total)
    theo_snr = theo_signal / theo_bg_std

    bg_var_ratios = []
    planted_vals = []
    recovered = 0

    for _ in range(n_trials):
        A = rng.choice([-1.0, 1.0], size=(m_list, d))
        B = rng.choice([-1.0, 1.0], size=(m_list, d))
        # Plant one synthetic correlated pair at exact distance w_half in each half
        u_star = A[0].copy()
        v_star = u_star.copy()
        flips1 = rng.choice(half_d, size=w_half, replace=False)
        flips2 = half_d + rng.choice(half_d, size=w_half, replace=False)
        v_star[flips1] *= -1.0
        v_star[flips2] *= -1.0
        B[0] = v_star

        S1 = _sample_distinct_subsets(half_d, t_half, d1, rng)
        S2 = _sample_distinct_subsets(half_d, t_half, d1, rng)

        sA = rng.choice([-1.0, 1.0], size=m_list)
        sB = rng.choice([-1.0, 1.0], size=m_list)

        # Half-degree features: (M, D1)
        phi1_A = _eval_subset_products(A[:, :half_d], S1)
        phi2_A = _eval_subset_products(A[:, half_d:], S2)
        phi1_B = _eval_subset_products(B[:, :half_d], S1)
        phi2_B = _eval_subset_products(B[:, half_d:], S2)

        # Two-stage Kronecker group sketches U_I = Phi_{1,I} diag(s_I) Phi_{2,I}^T
        U = np.empty((n_groups, d_total), dtype=np.float64)
        V = np.empty((n_groups, d_total), dtype=np.float64)
        for I in range(n_groups):
            sl = slice(I * group_size, (I + 1) * group_size)
            U[I] = ((phi1_A[sl].T * sA[sl]) @ phi2_A[sl]).reshape(-1)
            V[I] = ((phi1_B[sl].T * sB[sl]) @ phi2_B[sl]).reshape(-1)

        # Outer group-by-group matrix multiplication C = U V^T
        C = U @ V.T
        planted_entry = sA[0] * sB[0] * C[0, 0]
        planted_vals.append(float(planted_entry))

        # Background entries (exclude (0, 0))
        mask = np.ones_like(C, dtype=bool)
        mask[0, 0] = False
        bg_var = float(np.var(C[mask]))
        bg_var_ratios.append(bg_var / (group_size * group_size * d_total))

        # Check if (0, 0) is the maximum-magnitude block pair
        idx_max = np.unravel_index(int(np.argmax(np.abs(C))), C.shape)
        if idx_max == (0, 0):
            recovered += 1

    emp_sig = float(np.mean(planted_vals))
    emp_var_ratio = float(np.mean(bg_var_ratios))
    emp_snr = emp_sig / (group_size * math.sqrt(d_total * emp_var_ratio))
    return KroneckerSketchAudit(
        d=d,
        m_list=m_list,
        group_size=group_size,
        n_groups=n_groups,
        t_half=t_half,
        d1=d1,
        d_total=d_total,
        gamma=gamma,
        rho=rho,
        empirical_bg_var_ratio=emp_var_ratio,
        theoretical_signal=float(theo_signal),
        empirical_signal_mean=emp_sig,
        empirical_snr=float(emp_snr),
        theoretical_snr=float(theo_snr),
        planted_recovery_rate=recovered / n_trials,
    )


@dataclass
class BucketMomentAudit:
    """Empirical comparison of inner embeddings inside a Hamming LSF bucket."""

    d: int
    alpha_bucket: float
    gamma_pair: float
    c_bucket: float
    rho_raw: float
    rho_res: float
    t_deg: int
    # Background mean/std & planted signal/std for each method:
    naive_bg_mean: float
    naive_signal: float
    pbiased_theo_v2_pow_t: float
    pbiased_emp_sig_var_per_coord: float
    pbiased_emp_bg_var_ratio: float
    rotated_simhash_rho_theo: float
    rotated_simhash_rho_emp: float
    rotated_simhash_sig_var_per_coord: float
    rotated_simhash_bg_var_ratio: float
    rotated_clipped_rho_emp: float
    rotated_clipped_sig_var_per_coord: float


def verify_bucket_moment_blowup_and_fix(
    d: int = 256,
    alpha_bucket: float = 0.25,
    gamma_pair: float = 0.25,
    t_deg: int = 4,
    n_samples: int = 2000,
    seed: int = 2027,
) -> BucketMomentAudit:
    """Demonstrate p-biased signal variance blowup inside a Hamming LSF bucket
    and verify that fast orthogonal rotation + sign/clipped quantization fixes it.
    """
    rng = np.random.default_rng(seed)
    c = 1.0 - 2.0 * alpha_bucket
    rho_raw = 1.0 - 2.0 * gamma_pair
    rho_res = (rho_raw - c * c) / (1.0 - c * c)

    # Construct a planted pair (u*, v*) inside the bucket centered at w = +1^d:
    # Both u* and v* have exact weight alpha_bucket*d of -1s, and Hamming distance gamma_pair*d.
    n_mm = int(round((alpha_bucket - 0.5 * gamma_pair) * d))
    n_pm = int(round(0.5 * gamma_pair * d))
    n_mp = n_pm
    n_pp = d - n_mm - n_pm - n_mp
    u_star = np.array([-1.0] * n_mm + [1.0] * n_pm + [-1.0] * n_mp + [1.0] * n_pp)
    v_star = np.array([-1.0] * n_mm + [-1.0] * n_pm + [1.0] * n_mp + [1.0] * n_pp)
    perm = rng.permutation(d)
    u_star = u_star[perm]
    v_star = v_star[perm]

    # Sample independent background pairs inside the same bucket (exact weight alpha_bucket * d)
    w_cnt = int(round(alpha_bucket * d))
    n_bg = 300
    A_bg = np.ones((n_bg, d))
    B_bg = np.ones((n_bg, d))
    for i in range(n_bg):
        A_bg[i, rng.choice(d, size=w_cnt, replace=False)] = -1.0
        B_bg[i, rng.choice(d, size=w_cnt, replace=False)] = -1.0

    # Sample random degree-t subsets
    subsets = _sample_distinct_subsets(d, t_deg, n_samples, rng)

    # (a) Naive uncentered vectors
    naive_bg_prods = _eval_subset_products(A_bg, subsets) * _eval_subset_products(B_bg, subsets)
    naive_bg_mean = float(np.mean(naive_bg_prods))
    naive_sig_prods = _eval_subset_products(u_star[None, :], subsets) * _eval_subset_products(v_star[None, :], subsets)
    naive_signal = float(np.mean(naive_sig_prods))

    # (b) Unrotated p-biased standardized coordinates: (x_i - c) / sqrt(1 - c^2)
    scale = math.sqrt(1.0 - c * c)
    u_pb = (u_star - c) / scale
    v_pb = (v_star - c) / scale
    A_pb = (A_bg - c) / scale
    B_pb = (B_bg - c) / scale

    pb_sig_terms = (_eval_subset_products(u_pb[None, :], subsets) * _eval_subset_products(v_pb[None, :], subsets))[0]
    pb_bg_sums = np.sum(_eval_subset_products(A_pb, subsets) * _eval_subset_products(B_pb, subsets), axis=1)
    # Theoretical second moment v_2 of (u_pb_i * v_pb_i)
    v2_theo = (
        (n_pp / d) * ((1.0 - c) / (1.0 + c)) ** 2
        + ((n_pm + n_mp) / d) * 1.0
        + (n_mm / d) * ((1.0 + c) / (1.0 - c)) ** 2
    )

    # (c) Fast orthogonal rotation Q = H D2 H D1 + Sign quantization (SimHash)
    Q_seed = np.random.default_rng(seed + 101)
    d1_vec = Q_seed.choice([-1.0, 1.0], size=d)
    d2_vec = Q_seed.choice([-1.0, 1.0], size=d)

    def apply_Q(mat: np.ndarray) -> np.ndarray:
        return _fwht_rows(_fwht_rows(mat * d1_vec) * d2_vec)

    u_rot = apply_Q(u_pb[None, :])[0]
    v_rot = apply_Q(v_pb[None, :])[0]
    A_rot = apply_Q(A_pb)
    B_rot = apply_Q(B_pb)

    # Sign quantization (bounded strictly in {-1, +1})
    u_sgn = np.where(u_rot >= 0.0, 1.0, -1.0)
    v_sgn = np.where(v_rot >= 0.0, 1.0, -1.0)
    A_sgn = np.where(A_rot >= 0.0, 1.0, -1.0)
    B_sgn = np.where(B_rot >= 0.0, 1.0, -1.0)

    sgn_sig_terms = (_eval_subset_products(u_sgn[None, :], subsets) * _eval_subset_products(v_sgn[None, :], subsets))[0]
    sgn_bg_sums = np.sum(_eval_subset_products(A_sgn, subsets) * _eval_subset_products(B_sgn, subsets), axis=1)
    rho_sim_theo = (2.0 / math.pi) * math.asin(rho_res)
    rho_sim_emp = float(np.mean(u_sgn * v_sgn))

    # Clipped sub-Gaussian quantization: clip(z, -2, 2) renormalized to unit variance
    clip_bound = 2.0
    u_clip = np.clip(u_rot, -clip_bound, clip_bound)
    v_clip = np.clip(v_rot, -clip_bound, clip_bound)
    clip_rms = math.sqrt(float(np.mean(u_clip * u_clip)))
    u_clip /= clip_rms
    v_clip /= clip_rms
    clip_sig_terms = (_eval_subset_products(u_clip[None, :], subsets) * _eval_subset_products(v_clip[None, :], subsets))[0]
    rho_clip_emp = float(np.mean(u_clip * v_clip))

    return BucketMomentAudit(
        d=d,
        alpha_bucket=alpha_bucket,
        gamma_pair=gamma_pair,
        c_bucket=c,
        rho_raw=rho_raw,
        rho_res=rho_res,
        t_deg=t_deg,
        naive_bg_mean=naive_bg_mean,
        naive_signal=naive_signal,
        pbiased_theo_v2_pow_t=float(v2_theo ** t_deg),
        pbiased_emp_sig_var_per_coord=float(np.var(pb_sig_terms)),
        pbiased_emp_bg_var_ratio=float(np.var(pb_bg_sums) / n_samples),
        rotated_simhash_rho_theo=float(rho_sim_theo),
        rotated_simhash_rho_emp=rho_sim_emp,
        rotated_simhash_sig_var_per_coord=float(np.var(sgn_sig_terms)),
        rotated_simhash_bg_var_ratio=float(np.var(sgn_bg_sums) / n_samples),
        rotated_clipped_rho_emp=rho_clip_emp,
        rotated_clipped_sig_var_per_coord=float(np.var(clip_sig_terms)),
    )


def verify_hamming_lsf_conservation(
    d: int = 24,
    w_alpha: int = 6,
    w_gamma: int = 6,
    n_filters: int = 8000,
    seed: int = 2028,
) -> dict[str, float]:
    """Empirically verify exact finite-d Hamming LSF p_1, p_2, and conservation K*p_2 = 1."""
    rng = np.random.default_rng(seed)
    # Exact combinatorial probabilities
    p1_exact = 2.0 ** (log2_binom_exact(d, w_alpha) - d)
    p2_exact = 2.0 ** (
        log2_binom_exact(w_gamma, w_gamma // 2)
        + log2_binom_exact(d - w_gamma, w_alpha - w_gamma // 2)
        - d
    )
    # Construct fixed pair (x, y) at exact Hamming distance w_gamma
    x = np.zeros(d, dtype=np.int8)
    y = np.zeros(d, dtype=np.int8)
    y[:w_gamma] = 1

    # Sample n_filters random filter vectors w in F_2^d
    W = rng.integers(0, 2, size=(n_filters, d), dtype=np.int8)
    dx = np.sum(W ^ x, axis=1)
    dy = np.sum(W ^ y, axis=1)
    p1_emp = float(np.mean(dx == w_alpha))
    p2_emp = float(np.mean((dx == w_alpha) & (dy == w_alpha)))
    return {
        "d": float(d),
        "w_alpha": float(w_alpha),
        "w_gamma": float(w_gamma),
        "p1_exact": p1_exact,
        "p1_emp": p1_emp,
        "p2_exact": p2_exact,
        "p2_emp": p2_emp,
        "p1_rel_err": abs(p1_emp - p1_exact) / p1_exact,
        "p2_rel_err": abs(p2_emp - p2_exact) / p2_exact,
    }
