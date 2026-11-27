"""Path 3 Lab: Classical Frequency-Sample Surrogates & Extended Regev Post-Processing Frontier."""

from __future__ import annotations

import math
import random
import statistics
import time
from typing import Any

import numpy as np
from sympy.functions.combinatorial.numbers import jacobi_symbol

from research.factoring.math_utils import (
    generate_balanced_semiprime,
    sieve_primes,
    verify_factorization,
)
from research.factoring.native_lll import bkz_gmp_c, lll_gmp_c
from research.factoring.regev_2023 import (
    _check_regev_vector,
    generate_oracle_friendly_semiprime,
    regev_oracle_dual_samples,
)


def _select_coprime_primes(n: int, d: int, limit: int = 1000) -> list[int]:
    primes = [pr for pr in sieve_primes(limit) if math.gcd(pr, n) == 1][:d]
    if len(primes) < d:
        raise ValueError(f"Requested d={d} coprime primes below {limit}, found {len(primes)}")
    return primes


def _sample_collision_free_set(
    n: int,
    bases: list[int],
    sample_size: int,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build collision-free domain S using ONLY public N, plus any first observed collision period."""
    d = len(bases)
    box = 16
    seen: dict[int, tuple[int, ...]] = {}
    pts: list[tuple[int, ...]] = []
    vals: list[int] = []
    coll_period: list[int] | None = None

    for _ in range(sample_size * 120):
        x = tuple(rng.randrange(box) for _ in range(d))
        g = 1
        for b, xi in zip(bases, x):
            if xi:
                g = (g * pow(b, xi, n)) % n
        if g in seen:
            prev = seen[g]
            if prev != x and coll_period is None and math.gcd(g, n) == 1:
                coll_period = [ai - bi for ai, bi in zip(x, prev)]
            continue
        seen[g] = x
        if len(pts) < sample_size:
            pts.append(x)
            vals.append(g)
        if len(pts) >= sample_size and coll_period is not None:
            break

    # If no collision occurred in small box, run birthday search using ONLY public N
    if coll_period is None:
        box_b = 32
        b_seen: dict[int, tuple[int, ...]] = {}
        for _ in range(60_000):
            x = tuple(rng.randrange(box_b) for _ in range(d))
            g = 1
            for b, xi in zip(bases, x):
                if xi:
                    g = (g * pow(b, xi, n)) % n
            if g in b_seen:
                prev = b_seen[g]
                if prev != x and math.gcd(g, n) == 1:
                    coll_period = [ai - bi for ai, bi in zip(x, prev)]
                    break
            else:
                b_seen[g] = x

    if len(pts) < sample_size or coll_period is None:
        raise RuntimeError("Failed to construct collision-free set and public birthday collision")

    return np.array(pts, dtype=np.float64), np.array(vals, dtype=np.int64), coll_period


def _probe_dft_stats(
    n: int,
    X: np.ndarray,
    G: np.ndarray,
    a_vals: np.ndarray,
    W_true: np.ndarray,
    W_rand: np.ndarray,
) -> dict[str, float]:
    """Compute average Fourier power |F_a(w)|^2 across characters a_vals on true L* vs random probes."""
    phases_g = ((a_vals[:, None] * G[None, :]) % n) / float(n)
    E_g = np.exp((2j * math.pi) * phases_g)

    def _per_probe_powers(W_mat: np.ndarray) -> np.ndarray:
        E_w = np.exp((-2j * math.pi) * (W_mat @ X.T))
        F = (E_g @ E_w.T) / float(X.shape[0])
        return np.mean(np.abs(F) ** 2, axis=0)

    pt = _per_probe_powers(W_true)
    pr = _per_probe_powers(W_rand)
    mt, st = float(np.mean(pt)), float(np.std(pt, ddof=1)) if len(pt) > 1 else 0.0
    mr, sr = float(np.mean(pr)), float(np.std(pr, ddof=1)) if len(pr) > 1 else 0.0
    se = math.sqrt((st * st) / max(1, len(pt)) + (sr * sr) / max(1, len(pr)))
    z_score = (mt - mr) / max(1e-18, se)
    snr = mt / max(1e-18, mr)
    return {
        "mean_power_true": mt,
        "std_power_true": st,
        "mean_power_rand": mr,
        "std_power_rand": sr,
        "snr": snr,
        "z_score": z_score,
    }


def zero_collision_spectral_flatness_audit(
    bits: int = 24,
    d: int = 4,
    sample_size: int = 128,
    n_chars: int = 256,
    n_probes: int = 16,
    seed: int = 8001,
) -> dict[str, Any]:
    """Prove exact 1/|S| spectral flatness without collisions vs sharp spike once collisions exist."""
    rng = random.Random(seed)

    # 1. Exact sum over all a in Z_N on N=143 (d=2, |S|=8) verifying exact algebraic identity
    n_ex, p_ex, q_ex = 143, 11, 13
    prs_ex = _select_coprime_primes(n_ex, 2, limit=50)
    b_ex = [(pr * pr) % n_ex for pr in prs_ex]
    X_ex_l: list[tuple[int, int]] = []
    G_ex_l: list[int] = []
    seen_ex: set[int] = set()
    for x0 in range(10):
        for x1 in range(10):
            val = (pow(b_ex[0], x0, n_ex) * pow(b_ex[1], x1, n_ex)) % n_ex
            if val not in seen_ex:
                seen_ex.add(val)
                X_ex_l.append((x0, x1))
                G_ex_l.append(val)
                if len(X_ex_l) == 8:
                    break
        if len(X_ex_l) == 8:
            break
    X_ex = np.array(X_ex_l, dtype=np.float64)
    G_ex = np.array(G_ex_l, dtype=np.int64)
    a_all = np.arange(n_ex, dtype=np.int64)
    scale_t = 1 << 30
    wt_ex = np.array(
        regev_oracle_dual_samples(p_ex, q_ex, prs_ex, 8, sigma=0.0, scale_S=scale_t, rng=rng),
        dtype=np.float64,
    ) / float(scale_t)
    wr_ex = np.array([[rng.random(), rng.random()] for _ in range(8)], dtype=np.float64)
    st_ex = _probe_dft_stats(n_ex, X_ex, G_ex, a_all, wt_ex, wr_ex)
    theo_ex = 1.0 / 8.0
    exact_identity_max_err = max(
        abs(st_ex["mean_power_true"] - theo_ex),
        abs(st_ex["mean_power_rand"] - theo_ex),
    )

    # 2. Live unconstrained bits-bit semiprime: collision-free vs collision-injected cliques
    n, p, q = generate_balanced_semiprime(bits, rng)
    primes = _select_coprime_primes(n, d, limit=200)
    bases = [(pr * pr) % n for pr in primes]
    X_clean, G_clean, z_coll = _sample_collision_free_set(n, bases, sample_size, rng)

    W_true = (
        np.array(
            regev_oracle_dual_samples(p, q, primes, n_probes, sigma=0.0, scale_S=scale_t, rng=rng),
            dtype=np.float64,
        )
        / float(scale_t)
    )
    W_rand = np.array([[rng.random() for _ in range(d)] for _ in range(n_probes)], dtype=np.float64)
    a_rand = np.array([rng.randrange(1, n) for _ in range(n_chars)], dtype=np.int64)
    clean_stats = _probe_dft_stats(n, X_clean, G_clean, a_rand, W_true, W_rand)

    # Construct S_coll by replicating 16 anchor points x_r across x_r + t * z_coll (t=0..7)
    n_anchors = max(4, sample_size // 8)
    clique_len = sample_size // n_anchors
    coll_pts: list[list[int]] = []
    coll_vals: list[int] = []
    seen_pts: set[tuple[int, ...]] = set()
    anchor_idx = 0
    while len(coll_pts) < n_anchors * clique_len and anchor_idx < len(X_clean):
        base_x = [int(v) for v in X_clean[anchor_idx]]
        g_anchor = int(G_clean[anchor_idx])
        anchor_idx += 1
        candidate_clique = []
        for t in range(clique_len):
            pt = tuple(base_x[k] + t * z_coll[k] for k in range(d))
            if pt in seen_pts:
                candidate_clique = []
                break
            candidate_clique.append(pt)
        if not candidate_clique:
            continue
        for pt in candidate_clique:
            seen_pts.add(pt)
            coll_pts.append(list(pt))
            coll_vals.append(g_anchor)
    X_coll = np.array(coll_pts, dtype=np.float64)
    G_coll = np.array(coll_vals, dtype=np.int64)
    coll_stats = _probe_dft_stats(n, X_coll, G_coll, a_rand, W_true, W_rand)

    return {
        "bits": bits,
        "d": d,
        "sample_size": sample_size,
        "seed": seed,
        "theo_flat_power": 1.0 / float(sample_size),
        "exact_identity_N": n_ex,
        "exact_identity_theo": theo_ex,
        "exact_identity_max_err": exact_identity_max_err,
        "clean_mean_power_true": clean_stats["mean_power_true"],
        "clean_mean_power_rand": clean_stats["mean_power_rand"],
        "clean_snr": clean_stats["snr"],
        "clean_z_score": clean_stats["z_score"],
        "clean_has_signal": abs(clean_stats["z_score"]) > 3.0,
        "coll_sample_size": int(len(X_coll)),
        "coll_mean_power_true": coll_stats["mean_power_true"],
        "coll_mean_power_rand": coll_stats["mean_power_rand"],
        "coll_snr": coll_stats["snr"],
        "coll_z_score": coll_stats["z_score"],
    }


def fejer_proximity_surrogate_audit(
    bits: int = 24,
    d: int = 4,
    sample_size: int = 128,
    max_freq_A: int = 64,
    n_probes: int = 16,
    seed: int = 8001,
) -> dict[str, Any]:
    """Test whether low-frequency Fejer modular proximity a=1..A leaks L* without collisions."""
    rng = random.Random(seed)
    n, p, q = generate_balanced_semiprime(bits, rng)
    primes = _select_coprime_primes(n, d, limit=200)
    bases = [(pr * pr) % n for pr in primes]
    X_clean, G_clean, _ = _sample_collision_free_set(n, bases, sample_size, rng)

    scale_t = 1 << 30
    W_true = (
        np.array(
            regev_oracle_dual_samples(p, q, primes, n_probes, sigma=0.0, scale_S=scale_t, rng=rng),
            dtype=np.float64,
        )
        / float(scale_t)
    )
    W_rand = np.array([[rng.random() for _ in range(d)] for _ in range(n_probes)], dtype=np.float64)
    a_fej = np.arange(1, max_freq_A + 1, dtype=np.int64)
    st = _probe_dft_stats(n, X_clean, G_clean, a_fej, W_true, W_rand)
    return {
        "bits": bits,
        "d": d,
        "sample_size": sample_size,
        "max_freq_A": max_freq_A,
        "seed": seed,
        "theo_flat_power": 1.0 / float(sample_size),
        "mean_power_true": st["mean_power_true"],
        "mean_power_rand": st["mean_power_rand"],
        "snr": st["snr"],
        "z_score": st["z_score"],
        "has_significant_signal": abs(st["z_score"]) > 3.0,
    }


def jacobi_parity_fft_audit(
    bits: int = 32,
    d: int = 4,
    grid_L: int = 8,
    seed: int = 8001,
) -> dict[str, Any]:
    """Prove classical Jacobi-symbol FFT concentrates 100% power solely on mod-2 parity vector s/2."""
    rng = random.Random(seed)
    n, _, _ = generate_balanced_semiprime(bits, rng)
    primes = _select_coprime_primes(n, d, limit=200)
    j_vec = [int(jacobi_symbol(pr, n)) for pr in primes]
    s_bits = [0 if jv == 1 else 1 for jv in j_vec]

    idx = np.indices((grid_L,) * d)
    parity = np.zeros((grid_L,) * d, dtype=np.int64)
    for ax, sb in enumerate(s_bits):
        if sb:
            parity ^= idx[ax] & 1
    J_grid = np.where(parity == 0, 1.0, -1.0)

    # Cross-check spot entries directly against sympy jacobi_symbol(prod p_i^{x_i}, N)
    spot_exact = True
    for _ in range(8):
        pt = tuple(rng.randrange(grid_L) for _ in range(d))
        prod_val = 1
        for pr, ex in zip(primes, pt):
            prod_val = (prod_val * pow(pr, ex, n)) % n
        if int(jacobi_symbol(prod_val, n)) != int(J_grid[pt]):
            spot_exact = False
            break

    J_hat = np.abs(np.fft.fftn(J_grid) / float(grid_L ** d)) ** 2
    peak_idx = tuple(int(v) for v in np.unravel_index(int(np.argmax(J_hat)), J_hat.shape))
    peak_power = float(J_hat[peak_idx])
    non_peak_max = float(np.max(np.where(J_hat < 0.99, J_hat, 0.0)))
    peak_w = [idx_val / float(grid_L) for idx_val in peak_idx]
    expected_w = [0.5 * sb for sb in s_bits]

    return {
        "bits": bits,
        "d": d,
        "grid_L": grid_L,
        "seed": seed,
        "peak_power": peak_power,
        "non_peak_max": non_peak_max,
        "peak_w": peak_w,
        "expected_parity_w": expected_w,
        "spot_jacobi_exact": spot_exact,
        "parity_only_exact": bool(
            spot_exact and peak_power > 0.999999 and non_peak_max < 1e-12 and peak_w == expected_w
        ),
    }


def smooth_subgroup_projection_audit(
    bits_smooth: int = 96,
    bits_unconstrained: int = 64,
    smooth_bound: int = 1000,
    d: int = 8,
    seed: int = 8001,
) -> dict[str, Any]:
    """Show classical subgroup projection b_i^M mod N incrementally collapses to Pollard p-1."""
    rng = random.Random(seed)
    n_sm, p_sm, q_sm = generate_oracle_friendly_semiprime(bits_smooth, rng, max_pm1_prime=smooth_bound)
    n_un, p_un, q_un = generate_balanced_semiprime(bits_unconstrained, rng)
    prime_steps = sieve_primes(smooth_bound)

    def _run_proj(n_val: int) -> tuple[bool, int | None, int]:
        prs = _select_coprime_primes(n_val, d, limit=300)
        trivial_bases = 0
        fac_found: int | None = None
        for pr in prs:
            u = (pr * pr) % n_val
            for r in prime_steps:
                pk = r
                while pk * r <= smooth_bound:
                    pk *= r
                u = pow(u, pk, n_val)
                g = math.gcd(u - 1, n_val)
                if 1 < g < n_val and fac_found is None:
                    fac_found = g
                    break
            if u == 1:
                trivial_bases += 1
        return (fac_found is not None), fac_found, trivial_bases

    sm_ok, sm_fac, _ = _run_proj(n_sm)
    un_ok, un_fac, un_triv = _run_proj(n_un)
    sm_verified = bool(sm_ok and sm_fac in (p_sm, q_sm) and verify_factorization(n_sm, {sm_fac: 1, n_sm // sm_fac: 1}))

    return {
        "seed": seed,
        "smooth_bound": smooth_bound,
        "bits_smooth": bits_smooth,
        "bits_unconstrained": bits_unconstrained,
        "smooth_factored": sm_verified,
        "smooth_factor": sm_fac,
        "unconstrained_factored": un_ok,
        "unconstrained_trivial_bases": un_triv,
        "collapses_to_pollard_pm1": bool(sm_verified and not un_ok),
    }


def _extract_strict_l0_relations(
    n: int,
    p: int,
    q: int,
    primes: list[int],
    k_rels: int,
    seed: int,
) -> list[list[int]]:
    """Extract k linearly independent strictly trivial L_0 vectors (prod p_i^{r_i} == +-1 mod N).

    Strictly verified NOT to split N individually (num +- den gives gcd in {1, N}).
    """
    d = len(primes)
    scale_s0 = 1 << 30
    rng = random.Random(seed + 17)
    W0 = regev_oracle_dual_samples(p, q, primes, d + 10, sigma=0.0, scale_S=scale_s0, rng=rng)
    B0 = _build_regev_dual_lattice(W0, scale_S=scale_s0)
    R0 = lll_gmp_c(B0, delta=0.99)

    def _is_strict_l0(vec: list[int]) -> bool:
        if not any(vec):
            return False
        num, den = 1, 1
        for pr, zi in zip(primes, vec):
            if zi > 0:
                num = (num * pow(pr, zi, n)) % n
            elif zi < 0:
                den = (den * pow(pr, -zi, n)) % n
        if (num - den) % n != 0 and (num + den) % n != 0:
            return False
        return math.gcd(num - den, n) in (0, n) or math.gcd(num + den, n) in (0, n)

    cands: list[list[int]] = []
    base_zs = [row[:d] for row in R0 if any(row[:d])]
    for z in base_zs:
        cands.append(z)
        cands.append([2 * v for v in z])

    chosen: list[list[int]] = []
    cur_rank = 0
    for vec in cands:
        if not _is_strict_l0(vec):
            continue
        test_mat = np.array(chosen + [vec], dtype=np.float64)
        new_rank = int(np.linalg.matrix_rank(test_mat))
        if new_rank > cur_rank:
            chosen.append(vec)
            cur_rank = new_rank
            if len(chosen) == k_rels:
                break

    if len(chosen) < k_rels:
        raise RuntimeError(f"Only extracted {len(chosen)}/{k_rels} strictly trivial L0 vectors")
    return chosen


def hybrid_l0_syndrome_denoise_audit(
    bits: int = 48,
    d: int = 6,
    m_samp: int = 16,
    k_rels: int = 3,
    seed: int = 8001,
) -> dict[str, Any]:
    """Use k trivial L_0 relations (unable to factor N) as syndrome checks to denoise QFT phases."""
    rng = random.Random(seed)
    n, p, q = generate_balanced_semiprime(bits, rng)
    primes = _select_coprime_primes(n, d, limit=200)
    l0_vecs = _extract_strict_l0_relations(n, p, q, primes, k_rels=k_rels, seed=seed)

    # Verify trivial L_0 relations cannot factor N on their own
    trivial_cannot_factor = all(_check_regev_vector(n, primes, r)[1] is None for r in l0_vecs)

    R_mat = np.array(l0_vecs, dtype=np.float64)
    P_pinv = R_mat.T @ np.linalg.inv(R_mat @ R_mat.T)

    # Measure empirical noise reduction ratio directly against paired clean oracle vectors at small sigma
    sig_probe = 2.0 ** -18
    S_probe = 1 << 24
    W_exact = regev_oracle_dual_samples(
        p, q, primes, 32, sigma=0.0, scale_S=S_probe, rng=random.Random(seed + 100)
    )
    rng_noise = random.Random(seed + 101)
    noise_std_probe = S_probe * sig_probe
    W_noisy = [
        [(int(round(rng_noise.gauss(0.0, noise_std_probe))) + x) % S_probe for x in row]
        for row in W_exact
    ]
    raw_errs: list[float] = []
    den_errs: list[float] = []
    for we, wn in zip(W_exact, W_noisy):
        w0 = np.array(we, dtype=np.float64) / float(S_probe)
        wt = np.array(wn, dtype=np.float64) / float(S_probe)
        syn = R_mat @ wt
        wh = (wt - P_pinv @ (syn - np.round(syn))) % 1.0
        de_raw = (wt - w0) - np.round(wt - w0)
        de_den = (wh - w0) - np.round(wh - w0)
        raw_errs.append(float(np.linalg.norm(de_raw)))
        den_errs.append(float(np.linalg.norm(de_den)))

    empirical_ratio = float(np.mean(den_errs) / max(1e-18, float(np.mean(raw_errs))))
    theoretical_ratio = math.sqrt((d - k_rels) / float(d))

    # Fine-grained 0.5-bit noise-cliff comparison (raw vs syndrome-denoised)
    raw_max_log2: float | None = None
    den_max_log2: float | None = None
    for half_b in range(-32, -16):
        lg = 0.5 * half_b
        sig = 2.0 ** lg
        scale_S = max(1 << 22, int(round(1.0 / sig)))
        W_int = regev_oracle_dual_samples(
            p, q, primes, m_samp, sigma=sig, scale_S=scale_S, rng=random.Random(seed + 200)
        )
        res_raw = regev_postprocess_v2(n, primes, W_int, scale_S=scale_S, use_bkz=False)
        if res_raw["solved"]:
            raw_max_log2 = lg

        W_den: list[list[int]] = []
        for row in W_int:
            wt = np.array(row, dtype=np.float64) / float(scale_S)
            syn = R_mat @ wt
            wh = (wt - P_pinv @ (syn - np.round(syn))) % 1.0
            W_den.append([int(round(v * scale_S)) % scale_S for v in wh])
        res_den = regev_postprocess_v2(n, primes, W_den, scale_S=scale_S, use_bkz=False)
        if res_den["solved"]:
            den_max_log2 = lg

    gain_bits = (
        (den_max_log2 - raw_max_log2)
        if (den_max_log2 is not None and raw_max_log2 is not None)
        else (0.5 if den_max_log2 is not None else 0.0)
    )

    return {
        "bits": bits,
        "d": d,
        "m_samp": m_samp,
        "k_rels": k_rels,
        "seed": seed,
        "unconstrained": bits <= 64,
        "trivial_rels_cannot_factor_alone": trivial_cannot_factor,
        "l0_norms": [round(math.sqrt(sum(v * v for v in vec)), 2) for vec in l0_vecs],
        "empirical_noise_ratio": empirical_ratio,
        "theoretical_noise_ratio": theoretical_ratio,
        "raw_max_log2_sigma": raw_max_log2,
        "denoised_max_log2_sigma": den_max_log2,
        "gain_bits": gain_bits,
    }


def _build_regev_dual_lattice(W: list[list[int]], scale_S: int, alpha: int = 1) -> list[list[int]]:
    d = len(W[0])
    m_samp = len(W)
    dim = d + m_samp
    basis: list[list[int]] = []
    for i in range(d):
        row = [0] * dim
        row[i] = 1
        for j in range(m_samp):
            row[d + j] = int(alpha) * int(W[j][i])
        basis.append(row)
    a_s = int(alpha) * int(scale_S)
    for j in range(m_samp):
        row = [0] * dim
        row[d + j] = a_s
        basis.append(row)
    return basis


def regev_postprocess_v2(
    n: int,
    primes: list[int],
    W: list[list[int]],
    scale_S: int,
    use_bkz: bool = False,
    beta: int = 20,
    max_tours: int = 3,
    alpha: int = 1,
) -> dict[str, Any]:
    """Native C99 LLL/BKZ-20 Regev post-processor with verified factor extraction."""
    t0 = time.perf_counter()
    d = len(primes)
    m_samp = len(W)
    dim = d + m_samp
    basis = _build_regev_dual_lattice(W, scale_S=scale_S, alpha=alpha)

    if use_bkz:
        reduced = bkz_gmp_c(basis, beta=beta, max_tours=max_tours, delta=0.99)
        method = f"bkz{beta}"
    else:
        reduced = lll_gmp_c(basis, delta=0.99)
        method = "lll"

    valid_L_vecs = 0
    factor_found: int | None = None
    shortest_z_norm: float | None = None
    short_zs: list[list[int]] = []

    for row in reduced:
        z = row[:d]
        if any(z):
            z_norm = math.sqrt(sum(zi * zi for zi in z))
            if shortest_z_norm is None or z_norm < shortest_z_norm:
                shortest_z_norm = z_norm
            short_zs.append(z)
            in_L, fac = _check_regev_vector(n, primes, z)
            if in_L:
                valid_L_vecs += 1
            if fac is not None and factor_found is None:
                if verify_factorization(n, {fac: 1, n // fac: 1}):
                    factor_found = fac

    if factor_found is None:
        check_cap = min(len(short_zs), d + 6)
        for i in range(check_cap):
            zi = short_zs[i]
            for j in range(i + 1, check_cap):
                zj = short_zs[j]
                for sgn in (1, -1):
                    comb = [zi[k] + sgn * zj[k] for k in range(d)]
                    in_L, fac = _check_regev_vector(n, primes, comb)
                    if in_L:
                        valid_L_vecs += 1
                    if fac is not None and verify_factorization(n, {fac: 1, n // fac: 1}):
                        factor_found = fac
                        break
                if factor_found is not None:
                    break
            if factor_found is not None:
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "solved": factor_found is not None,
        "factor": factor_found,
        "elapsed_ms": elapsed_ms,
        "dim": dim,
        "d": d,
        "m_samp": m_samp,
        "valid_L_vecs": valid_L_vecs,
        "shortest_z_norm": shortest_z_norm,
        "method": method,
    }


def _gen_semiprime_honest(bits: int, seed: int) -> tuple[int, int, int, bool]:
    rng = random.Random(seed)
    unconstrained = bits <= 64
    if unconstrained:
        n, p, q = generate_balanced_semiprime(bits, rng)
    else:
        n, p, q = generate_oracle_friendly_semiprime(bits, rng)
    return n, p, q, unconstrained


def regev_oversampling_and_bkz_sweep(
    bits: int,
    d: int,
    m_values: tuple[int, ...],
    log2_sigma_values: list[float],
    seed: int = 8001,
    run_bkz: bool = True,
    beta: int = 20,
    max_tours: int = 3,
) -> dict[str, Any]:
    """Measure exact noise tolerance cliff (log2 sigma_max) across oversampling m & LLL vs BKZ-20."""
    n, p, q, unconstrained = _gen_semiprime_honest(bits, seed)
    primes = _select_coprime_primes(n, d, limit=400)
    rows: list[dict[str, Any]] = []

    for m_samp in m_values:
        lll_best: float | None = None
        bkz_best: float | None = None
        lll_times: list[float] = []
        bkz_times: list[float] = []
        consec_fails = 0

        for lg in sorted(log2_sigma_values):
            sig = 2.0 ** lg
            scale_S = max(1 << 24, int(round(1.0 / sig)))
            W = regev_oracle_dual_samples(
                p, q, primes, m_samp, sigma=sig, scale_S=scale_S, rng=random.Random(seed + m_samp)
            )
            res_l = regev_postprocess_v2(n, primes, W, scale_S=scale_S, use_bkz=False)
            lll_times.append(float(res_l["elapsed_ms"]))
            if res_l["solved"]:
                lll_best = lg
                bkz_best = lg
                consec_fails = 0
                continue

            if run_bkz:
                res_b = regev_postprocess_v2(
                    n, primes, W, scale_S=scale_S, use_bkz=True, beta=beta, max_tours=max_tours
                )
                bkz_times.append(float(res_b["elapsed_ms"]))
                if res_b["solved"]:
                    bkz_best = lg
                    consec_fails = 0
                else:
                    consec_fails += 1
            else:
                consec_fails += 1

            if consec_fails >= 3:
                break

        bkz_gain = (
            (bkz_best - lll_best)
            if (bkz_best is not None and lll_best is not None)
            else 0.0
        )
        rows.append({
            "m_samp": m_samp,
            "dim": d + m_samp,
            "lll_max_log2_sigma": lll_best,
            "bkz_max_log2_sigma": bkz_best,
            "bkz_gain_bits": bkz_gain,
            "median_lll_ms": float(statistics.median(lll_times)) if lll_times else 0.0,
            "median_bkz_ms": float(statistics.median(bkz_times)) if bkz_times else None,
        })

    valid_l = [r["lll_max_log2_sigma"] for r in rows if r["lll_max_log2_sigma"] is not None]
    oversample_gain = (valid_l[-1] - valid_l[0]) if len(valid_l) >= 2 else 0.0
    return {
        "bits": bits,
        "d": d,
        "seed": seed,
        "unconstrained": unconstrained,
        "rows": rows,
        "oversampling_gain_bits": oversample_gain,
    }


def regev_quantized_phase_sweep(
    bits: int,
    d: int,
    m_samp: int,
    q_bits_list: tuple[int, ...],
    seed: int = 8001,
    run_bkz: bool = True,
    beta: int = 20,
    max_tours: int = 3,
) -> dict[str, Any]:
    """Measure minimum bits/coordinate q_min needed when exact QFT phases are rounded to q bits."""
    n, p, q, unconstrained = _gen_semiprime_honest(bits, seed)
    primes = _select_coprime_primes(n, d, limit=400)
    rows: list[dict[str, Any]] = []
    q_min_lll: int | None = None
    q_min_bkz: int | None = None

    for q_bits in sorted(q_bits_list):
        Q = 1 << q_bits
        W_q = regev_oracle_dual_samples(
            p, q, primes, m_samp, sigma=0.0, scale_S=Q, rng=random.Random(seed + m_samp)
        )
        res_l = regev_postprocess_v2(n, primes, W_q, scale_S=Q, use_bkz=False)
        lll_ok = bool(res_l["solved"])
        if lll_ok and q_min_lll is None:
            q_min_lll = q_bits

        if lll_ok:
            bkz_ok = True
            bkz_ms = None
            if q_min_bkz is None:
                q_min_bkz = q_bits
        elif run_bkz:
            res_b = regev_postprocess_v2(
                n, primes, W_q, scale_S=Q, use_bkz=True, beta=beta, max_tours=max_tours
            )
            bkz_ok = bool(res_b["solved"])
            bkz_ms = float(res_b["elapsed_ms"])
            if bkz_ok and q_min_bkz is None:
                q_min_bkz = q_bits
        else:
            bkz_ok = False
            bkz_ms = None

        rows.append({
            "q_bits": q_bits,
            "scale_S": Q,
            "lll_solved": lll_ok,
            "bkz_solved": bkz_ok,
            "lll_ms": float(res_l["elapsed_ms"]),
            "bkz_ms": bkz_ms,
        })

    q_best = q_min_bkz if q_min_bkz is not None else q_min_lll
    return {
        "bits": bits,
        "d": d,
        "m_samp": m_samp,
        "dim": d + m_samp,
        "seed": seed,
        "unconstrained": unconstrained,
        "q_min_lll": q_min_lll,
        "q_min_bkz": q_min_bkz,
        "min_total_phase_bits": (d * q_best) if q_best is not None else None,
        "rows": rows,
    }


def regev_corrupted_shot_ransac_factor(
    n: int,
    primes: list[int],
    W: list[list[int]],
    scale_S: int,
    m_sub: int = 12,
    max_trials: int = 300,
    seed: int = 8001,
) -> dict[str, Any]:
    """Decode Regev samples under shot corruption via naive LLL then RANSAC m_sub-shot consensus."""
    naive = regev_postprocess_v2(n, primes, W, scale_S=scale_S, use_bkz=False)
    if naive["solved"]:
        return {
            "naive_solved": True,
            "ransac_solved": True,
            "factor": naive["factor"],
            "trials_used": 0,
            "naive_ms": naive["elapsed_ms"],
            "ransac_ms": naive["elapsed_ms"],
        }

    rng = random.Random(seed)
    t0 = time.perf_counter()
    m_total = len(W)
    if m_total <= m_sub:
        return {
            "naive_solved": False,
            "ransac_solved": False,
            "factor": None,
            "trials_used": 0,
            "naive_ms": naive["elapsed_ms"],
            "ransac_ms": 0.0,
        }

    for tr in range(1, max_trials + 1):
        sub_idx = rng.sample(range(m_total), m_sub)
        W_sub = [W[i] for i in sub_idx]
        res = regev_postprocess_v2(n, primes, W_sub, scale_S=scale_S, use_bkz=False)
        if res["solved"]:
            return {
                "naive_solved": False,
                "ransac_solved": True,
                "factor": res["factor"],
                "trials_used": tr,
                "naive_ms": naive["elapsed_ms"],
                "ransac_ms": (time.perf_counter() - t0) * 1000.0,
            }

    return {
        "naive_solved": False,
        "ransac_solved": False,
        "factor": None,
        "trials_used": max_trials,
        "naive_ms": naive["elapsed_ms"],
        "ransac_ms": (time.perf_counter() - t0) * 1000.0,
    }


def regev_corrupted_shot_audit(
    bits: int = 64,
    d: int = 8,
    m_total: int = 36,
    bad_fracs: tuple[float, ...] = (0.10, 0.20, 0.25, 0.35, 0.45),
    m_sub: int = 12,
    log2_sigma: float = -18.0,
    max_trials: int = 300,
    seed: int = 8001,
) -> dict[str, Any]:
    """Compare full-batch naive LLL vs RANSAC decoding across 10%-45% completely random shots."""
    n, p, q, unconstrained = _gen_semiprime_honest(bits, seed)
    primes = _select_coprime_primes(n, d, limit=300)
    scale_S = 1 << 20
    sig = 2.0 ** log2_sigma
    W_clean = regev_oracle_dual_samples(
        p, q, primes, m_total, sigma=sig, scale_S=scale_S, rng=random.Random(seed)
    )

    rows: list[dict[str, Any]] = []
    for bf in bad_fracs:
        n_bad = max(1, round(m_total * bf))
        rng_c = random.Random(seed * 31 + n_bad)
        W_corr = [row[:] for row in W_clean]
        for bi in rng_c.sample(range(m_total), n_bad):
            W_corr[bi] = [rng_c.randrange(scale_S) for _ in range(d)]
        res = regev_corrupted_shot_ransac_factor(
            n, primes, W_corr, scale_S=scale_S, m_sub=m_sub, max_trials=max_trials, seed=seed + n_bad
        )
        rows.append({
            "bad_frac": bf,
            "n_bad": n_bad,
            "m_total": m_total,
            "m_sub": m_sub,
            "naive_solved": bool(res["naive_solved"]),
            "ransac_solved": bool(res["ransac_solved"]),
            "trials_used": int(res["trials_used"]),
            "ransac_ms": float(res["ransac_ms"]),
        })

    return {
        "bits": bits,
        "d": d,
        "m_total": m_total,
        "m_sub": m_sub,
        "seed": seed,
        "unconstrained": unconstrained,
        "rows": rows,
    }


def regev_high_dim_live_factor(
    bits: int,
    d: int,
    m_samp: int,
    s_bits: int,
    log2_sigma: float,
    use_bkz: bool = False,
    beta: int = 20,
    max_tours: int = 3,
    seed: int = 8001,
) -> dict[str, Any]:
    """Run live high-dim Regev factorization with exact prime verification and honest tagging."""
    n, p, q, unconstrained = _gen_semiprime_honest(bits, seed)
    primes = _select_coprime_primes(n, d, limit=600)
    scale_S = 1 << s_bits
    sig = 2.0 ** log2_sigma if log2_sigma > -100 else 0.0

    t_or0 = time.perf_counter()
    W = regev_oracle_dual_samples(
        p, q, primes, m_samp, sigma=sig, scale_S=scale_S, rng=random.Random(seed)
    )
    oracle_ms = (time.perf_counter() - t_or0) * 1000.0

    post = regev_postprocess_v2(
        n, primes, W, scale_S=scale_S, use_bkz=use_bkz, beta=beta, max_tours=max_tours
    )
    fac = post["factor"]
    verified = bool(fac in (p, q) and verify_factorization(n, {p: 1, q: 1}))

    return {
        "bits": bits,
        "d": d,
        "m_samp": m_samp,
        "dim": post["dim"],
        "s_bits": s_bits,
        "log2_sigma": log2_sigma,
        "seed": seed,
        "unconstrained": unconstrained,
        "solved": bool(post["solved"] and verified),
        "verified": verified,
        "factor": fac,
        "oracle_ms": oracle_ms,
        "lll_ms": float(post["elapsed_ms"]),
        "valid_L_vecs": post["valid_L_vecs"],
        "shortest_z_norm": post["shortest_z_norm"],
        "method": post["method"],
    }
