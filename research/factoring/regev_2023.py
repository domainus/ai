"""Regev (2023) multidimensional factoring: exact QFT simulator & classical LLL boundary lab."""

from __future__ import annotations

import math
import random
import time
from typing import Any

import numpy as np
from sympy.ntheory.residue_ntheory import discrete_log, primitive_root

from research.factoring.lll_bigint import lll_reduce_auto
from research.factoring.math_utils import (
    generate_balanced_semiprime,
    is_probable_prime,
    sieve_primes,
)


def _check_regev_vector(n: int, primes: list[int], z: list[int]) -> tuple[bool, int | None]:
    """Return (in_L, factor_or_None) for candidate exponent vector z."""
    if not any(z):
        return False, None
    # Guard against absurdly huge exponents
    if max(abs(zi) for zi in z) > 10_000_000:
        return False, None
    num = 1
    den = 1
    for p, zi in zip(primes, z):
        if zi > 0:
            num = (num * pow(p, zi, n)) % n
        elif zi < 0:
            den = (den * pow(p, -zi, n)) % n
    in_L = ((num * num - den * den) % n) == 0
    if not in_L:
        return False, None
    for diff in (num - den, num + den):
        g = math.gcd(diff, n)
        if 1 < g < n:
            return True, g
    return True, None


def regev_classical_postprocess(
    n: int,
    primes: list[int],
    W: list[list[int]],
    scale_S: int,
) -> dict[str, Any]:
    """Blind classical LLL decoder mapping noisy dual lattice samples W to factors of N."""
    t0 = time.perf_counter()
    d = len(primes)
    m_samp = len(W)
    dim = d + m_samp

    basis: list[list[int]] = []
    for i in range(d):
        row = [0] * dim
        row[i] = 1
        for j in range(m_samp):
            row[d + j] = int(W[j][i])
        basis.append(row)
    for j in range(m_samp):
        row = [0] * dim
        row[d + j] = int(scale_S)
        basis.append(row)

    reduced = lll_reduce_auto(basis, delta=0.99)

    valid_L_vecs = 0
    factor_found: int | None = None
    shortest_z_norm: float | None = None
    short_zs: list[list[int]] = []

    for r in reduced:
        z = r[:d]
        if any(z):
            z_norm = math.sqrt(sum(zi * zi for zi in z))
            if shortest_z_norm is None or z_norm < shortest_z_norm:
                shortest_z_norm = z_norm
            short_zs.append(z)
            in_L, fac = _check_regev_vector(n, primes, z)
            if in_L:
                valid_L_vecs += 1
            if fac is not None and factor_found is None:
                factor_found = fac

    # Also test pairwise sums/differences among short reduced vectors if not yet factored
    if factor_found is None:
        check_cap = min(len(short_zs), d + 3)
        for i in range(check_cap):
            zi = short_zs[i]
            for j in range(i + 1, check_cap):
                zj = short_zs[j]
                for sgn in (1, -1):
                    comb = [zi[k] + sgn * zj[k] for k in range(d)]
                    in_L, fac = _check_regev_vector(n, primes, comb)
                    if in_L:
                        valid_L_vecs += 1
                    if fac is not None:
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
    }


def regev_exact_quantum_sim(
    n: int,
    d: int = 2,
    D: int = 64,
    num_samples: int | None = None,
    seed: int = 42,
    return_spectrum: bool = False,
) -> dict[str, Any]:
    """Exact statevector simulation of Regev's d-dimensional QFT + blind classical LLL."""
    t_q0 = time.perf_counter()
    primes: list[int] = []
    for p in sieve_primes(200):
        if n % p == 0 and 1 < p < n:
            return {
                "solved": True,
                "factor": p,
                "t_qft_ms": 0.0,
                "t_lll_ms": 0.0,
                "elapsed_ms": 0.0,
                "d": d,
                "D": D,
                "m_samp": 0,
                "valid_L_vecs": 0,
                "W": [],
            }
        if math.gcd(p, n) == 1:
            primes.append(p)
        if len(primes) == d:
            break

    bases = [(p * p) % n for p in primes]
    # Precompute f(z_0, ..., z_{d-1}) = prod(b_i^{z_i}) mod n on (D,)*d grid
    grid = np.ones((1,) * d, dtype=np.int64)
    for axis, b_i in enumerate(bases):
        pows = np.empty(D, dtype=np.int64)
        cur = 1
        for z in range(D):
            pows[z] = cur
            cur = (cur * b_i) % n
        shape = [1] * d
        shape[axis] = D
        grid = (grid * pows.reshape(shape)) % n

    # d-dimensional Gaussian state centered at D/2
    R = D / 3.5
    coords = np.arange(D, dtype=np.float64) - (D / 2.0)
    sq_dist = np.zeros((1,) * d, dtype=np.float64)
    for axis in range(d):
        shape = [1] * d
        shape[axis] = D
        sq_dist = sq_dist + (coords.reshape(shape) ** 2)
    psi = np.exp(-math.pi * sq_dist / (R * R)).astype(np.complex128)
    psi /= np.linalg.norm(psi)

    flat_grid = grid.ravel()
    _, inv = np.unique(flat_grid, return_inverse=True)
    y_probs = np.bincount(inv, weights=(np.abs(psi.ravel()) ** 2))
    y_probs /= y_probs.sum()
    inv_grid = inv.reshape((D,) * d)

    m_samp = num_samples if num_samples is not None else (d + 4)
    rng = np.random.default_rng(seed)
    W: list[list[int]] = []
    spectrum_2d: list[list[float]] | None = None

    for shot in range(m_samp):
        y_idx = int(rng.choice(len(y_probs), p=y_probs))
        psi_c = np.where(inv_grid == y_idx, psi, 0.0)
        psi_c /= np.linalg.norm(psi_c)
        psi_hat = np.fft.fftn(psi_c) / (D ** (d / 2.0))
        probs = np.abs(psi_hat) ** 2
        probs /= probs.sum()
        if return_spectrum and shot == 0 and d == 2:
            spectrum_2d = np.round(probs, 8).tolist()
        flat_k = int(rng.choice(probs.size, p=probs.ravel()))
        k_tuple = np.unravel_index(flat_k, (D,) * d)
        W.append([int(v) for v in k_tuple])

    t_qft_ms = (time.perf_counter() - t_q0) * 1000.0
    post = regev_classical_postprocess(n, primes, W, scale_S=D)
    out: dict[str, Any] = {
        "solved": post["solved"],
        "factor": post["factor"],
        "t_qft_ms": t_qft_ms,
        "t_lll_ms": post["elapsed_ms"],
        "elapsed_ms": t_qft_ms + post["elapsed_ms"],
        "d": d,
        "D": D,
        "statevector_dim": D ** d,
        "m_samp": m_samp,
        "valid_L_vecs": post["valid_L_vecs"],
        "shortest_z_norm": post["shortest_z_norm"],
        "W": W,
    }
    if spectrum_2d is not None:
        out["spectrum_2d"] = spectrum_2d
    return out


_ORACLE_POOL: list[int] | None = None


def _get_oracle_pool(max_pm1_prime: int) -> list[int]:
    global _ORACLE_POOL
    if _ORACLE_POOL is None or _ORACLE_POOL[-1] > max_pm1_prime:
        _ORACLE_POOL = [p for p in sieve_primes(max_pm1_prime) if p >= 3]
    return _ORACLE_POOL


def _smooth_pm1_prime(bits: int, rng: random.Random, max_pm1_prime: int) -> int:
    pool = _get_oracle_pool(max_pm1_prime)
    while True:
        val = 2
        while val.bit_length() < bits - 14:
            val *= rng.choice(pool)
        rem_bits = bits - val.bit_length()
        cands = [p for p in pool if (rem_bits - 2) <= p.bit_length() <= rem_bits]
        if not cands:
            cands = pool[-200:]
        for _ in range(40):
            cand_p = val * rng.choice(cands) + 1
            if cand_p.bit_length() == bits and is_probable_prime(cand_p):
                return cand_p


def generate_oracle_friendly_semiprime(
    bits: int,
    rng: random.Random,
    max_pm1_prime: int = 1 << 16,
) -> tuple[int, int, int]:
    """Generate a balanced semiprime; unconstrained for <=64b, smooth-(p-1,q-1) for >64b so discrete_log runs classically."""
    if bits <= 64:
        return generate_balanced_semiprime(bits, rng)
    b1 = bits // 2
    b2 = bits - b1
    while True:
        p = _smooth_pm1_prime(b1, rng, max_pm1_prime)
        q = _smooth_pm1_prime(b2, rng, max_pm1_prime)
        if p != q:
            n = p * q
            if n.bit_length() == bits:
                return (n, p, q) if p < q else (n, q, p)


def regev_oracle_dual_samples(
    p: int,
    q: int,
    primes: list[int],
    num_samples: int,
    sigma: float,
    scale_S: int,
    rng: random.Random,
) -> list[list[int]]:
    """Generate exact modular-arithmetic QFT dual-lattice samples W in L* + N(0, sigma^2)."""
    pm1 = p - 1
    qm1 = q - 1
    gp = int(primitive_root(p))
    gq = int(primitive_root(q))
    alphas = [int(discrete_log(p, (pr * pr) % p, gp)) for pr in primes]
    betas = [int(discrete_log(q, (pr * pr) % q, gq)) for pr in primes]

    noise_std = scale_S * sigma
    W: list[list[int]] = []
    for _ in range(num_samples):
        cp = rng.randrange(pm1)
        cq = rng.randrange(qm1)
        row: list[int] = []
        for i in range(len(primes)):
            num_p = ((cp * alphas[i]) % pm1) * scale_S + (pm1 >> 1)
            num_q = ((cq * betas[i]) % qm1) * scale_S + (qm1 >> 1)
            exact_scaled = (num_p // pm1) + (num_q // qm1)
            jitter = int(round(rng.gauss(0.0, noise_std))) if noise_std > 0.0 else 0
            row.append((exact_scaled + jitter) % scale_S)
        W.append(row)
    return W


def regev_oracle_factor(
    n: int,
    p: int,
    q: int,
    d: int | None = None,
    sigma_mult: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Regev (2023) dual-lattice QFT oracle + blind classical LLL recovery."""
    bits = n.bit_length()
    if d is None:
        d = max(4, min(9, round(0.78 * math.sqrt(bits))))
    m_samp = d + 4
    primes = [pr for pr in sieve_primes(200) if math.gcd(pr, n) == 1][:d]

    z_est = math.sqrt(d) * (n ** (1.0 / d))
    sigma_nom = 1.0 / (24.0 * (z_est ** (1.0 + d / m_samp)) * (1.15 ** (d + m_samp)))
    sigma = sigma_nom * sigma_mult
    scale_S = max(10_000, int(round(1.0 / max(sigma_nom, 1e-40))))

    rng = random.Random(seed)
    t_or0 = time.perf_counter()
    W = regev_oracle_dual_samples(p, q, primes, m_samp, sigma, scale_S, rng)
    t_oracle_ms = (time.perf_counter() - t_or0) * 1000.0

    post = regev_classical_postprocess(n, primes, W, scale_S=scale_S)
    return {
        "solved": post["solved"],
        "factor": post["factor"],
        "bits": bits,
        "d": d,
        "m_samp": m_samp,
        "dim": post["dim"],
        "sigma_nom": sigma_nom,
        "sigma": sigma,
        "sigma_mult": sigma_mult,
        "scale_S_bits": scale_S.bit_length(),
        "t_oracle_ms": t_oracle_ms,
        "t_lll_ms": post["elapsed_ms"],
        "valid_L_vecs": post["valid_L_vecs"],
        "shortest_z_norm": post["shortest_z_norm"],
    }


def theoretical_resource_table() -> list[dict[str, Any]]:
    """Compare quantum gate complexity vs classical QFT statevector memory across bit sizes."""
    rows: list[dict[str, Any]] = []
    for bits in (32, 64, 128, 256, 512, 1024, 2048):
        d = max(4, round(math.sqrt(bits)))
        # Regev domain D ~ C * N^(1/(2d)) or ~ 2^(b/(2d) + 2)
        D_est = 1 << max(6, math.ceil(bits / (2.0 * d)) + 2)
        log10_states = d * math.log10(D_est)
        rows.append({
            "bits": bits,
            "shor_gates_b2": bits ** 2,
            "regev_d": d,
            "regev_gates_b15": round(bits ** 1.5),
            "regev_runs": round(math.sqrt(bits)),
            "classical_D_per_dim": D_est,
            "classical_log10_amplitudes": round(log10_states, 2),
        })
    return rows
