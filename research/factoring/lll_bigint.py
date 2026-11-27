"""Overflow-proof arbitrary-precision LLL reduction for large integer lattices."""

from __future__ import annotations

import math

import mpmath
import numpy as np


def _row_to_scaled_f64(row: list[int]) -> tuple[np.ndarray, int]:
    """Scale an arbitrary-precision integer row safely into float64 with exponent shift."""
    s = max((abs(x).bit_length() for x in row), default=0)
    if s <= 53:
        return np.array(row, dtype=np.float64), 0
    shift = s - 53
    return np.array([float(x >> shift) for x in row], dtype=np.float64), shift


def _scaled_round_int(val_f: float, exp2_f: float) -> int:
    """Return nearest Python int to val_f * 2^exp2_f without floating-point overflow."""
    if val_f == 0.0:
        return 0
    m_f, e_m = math.frexp(val_f)
    tot_e = exp2_f + e_m
    if tot_e < -1.0:
        return 0
    if tot_e <= 52.0:
        return int(round(val_f * (2.0 ** exp2_f)))
    e_int = int(math.floor(tot_e))
    frac = tot_e - e_int
    scaled = m_f * (2.0 ** (50.0 + frac))
    q_top = int(round(scaled))
    return q_top << (e_int - 50)


def lll_shifted_f64(basis: list[list[int]], delta: float = 0.99) -> list[list[int]]:
    """Unit-normalized two-pass MGS LLL with log2 norms and exact integer updates."""
    n = len(basis)
    if n <= 1:
        return [row[:] for row in basis]
    cols = len(basis[0])
    B = [row[:] for row in basis]
    u = np.zeros((n, cols), dtype=np.float64)
    e = np.zeros(n, dtype=np.float64)
    mu_m = np.zeros((n, n), dtype=np.float64)
    mu_e = np.zeros((n, n), dtype=np.float64)

    def gs_row(i: int) -> None:
        v, s_i = _row_to_scaled_f64(B[i])
        for j in range(i):
            if e[j] > -1e9:
                dot = float(np.dot(v, u[j]))
                v -= dot * u[j]
                dot2 = float(np.dot(v, u[j]))
                v -= dot2 * u[j]
                mu_m[i, j] = dot + dot2
                mu_e[i, j] = s_i - e[j]
            else:
                mu_m[i, j] = 0.0
                mu_e[i, j] = 0.0
        nrm = float(np.linalg.norm(v))
        if nrm > 0.0:
            u[i] = v / nrm
            e[i] = s_i + math.log2(nrm)
        else:
            u[i].fill(0.0)
            e[i] = -1e12

    gs_row(0)
    k = 1
    max_k = 0
    while k < n:
        if k > max_k:
            gs_row(k)
            max_k = k
        for _ in range(128):
            changed = False
            for j in range(k - 1, -1, -1):
                q_int = _scaled_round_int(float(mu_m[k, j]), float(mu_e[k, j]))
                if q_int != 0:
                    bk, bj = B[k], B[j]
                    for c in range(cols):
                        bk[c] -= q_int * bj[c]
                    changed = True
                    gs_row(k)
            if not changed:
                break

        if e[k - 1] <= -1e9:
            k += 1
            continue
        mu_exp = float(mu_e[k, k - 1])
        mu_kk1 = float(mu_m[k, k - 1]) * (2.0 ** mu_exp) if mu_exp < 50.0 else 1e15
        rhs = delta - mu_kk1 * mu_kk1
        if rhs <= 0.0 or (e[k] > -1e9 and 2.0 * (e[k] - e[k - 1]) >= math.log2(rhs) - 1e-12):
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            gs_row(k - 1)
            gs_row(k)
            max_k = k
            k = max(k - 1, 1)
    return B


def lll_mpmath(
    basis: list[list[int]],
    delta_num: int = 99,
    delta_den: int = 100,
    prec: int | None = None,
    max_size_red_passes: int = 64,
    max_swaps: int = 50_000,
) -> list[list[int]]:
    """Lazy single-row mpmath LLL for higher-dimensional or ill-conditioned big-int lattices."""
    n = len(basis)
    if n <= 1:
        return [row[:] for row in basis]
    cols = len(basis[0])
    B = [row[:] for row in basis]
    work_prec = prec if prec is not None else max(224, 24 * n + 64)

    with mpmath.workprec(work_prec):
        mpf = mpmath.mpf
        half = mpf("0.5")
        delta = mpf(delta_num) / mpf(delta_den)
        ortho = [[mpf(0)] * cols for _ in range(n)]
        mu = [[mpf(0)] * n for _ in range(n)]
        norm_sq = [mpf(0)] * n

        def gs_row(i: int) -> None:
            v = [mpf(x) for x in B[i]]
            mu_i = mu[i]
            for j in range(i):
                denom = norm_sq[j]
                if denom > 0:
                    oj = ortho[j]
                    m_ij = sum(v[c] * oj[c] for c in range(cols)) / denom
                else:
                    m_ij = mpf(0)
                mu_i[j] = m_ij
                if m_ij != 0:
                    oj = ortho[j]
                    for c in range(cols):
                        v[c] -= m_ij * oj[c]
            ortho[i] = v
            norm_sq[i] = sum(x * x for x in v)

        gs_row(0)
        k = 1
        max_k = 0
        swaps = 0
        while k < n:
            if k > max_k:
                gs_row(k)
                max_k = k
            for _sr_pass in range(max_size_red_passes):
                changed = False
                for j in range(k - 1, -1, -1):
                    m_kj = mu[k][j]
                    if abs(m_kj) > half:
                        q_int = int(mpmath.nint(m_kj))
                        if q_int != 0:
                            bk, bj = B[k], B[j]
                            for c in range(cols):
                                bk[c] -= q_int * bj[c]
                            mu[k][j] -= q_int
                            mj = mu[j]
                            for i in range(j):
                                mu[k][i] -= q_int * mj[i]
                            changed = True
                if not changed:
                    break
                gs_row(k)

            lhs = norm_sq[k]
            m_kk1 = mu[k][k - 1]
            rhs = (delta - m_kk1 * m_kk1) * norm_sq[k - 1]
            if lhs >= rhs:
                k += 1
            else:
                swaps += 1
                if swaps >= max_swaps:
                    break
                B[k], B[k - 1] = B[k - 1], B[k]
                gs_row(k - 1)
                gs_row(k)
                max_k = k
                k = max(k - 1, 1)
    return B


def lll_reduce_auto(basis: list[list[int]], delta: float = 0.99) -> list[list[int]]:
    """Select shifted-f64 LLL for dim <= 12 or compact entries (<=45b), else mpmath LLL."""
    n = len(basis)
    if n <= 12:
        return lll_shifted_f64(basis, delta=delta)
    max_bits = max((abs(x).bit_length() for row in basis for x in row), default=0)
    if n <= 24 and max_bits <= 45:
        return lll_shifted_f64(basis, delta=delta)
    return lll_mpmath(basis, delta_num=round(delta * 1000), delta_den=1000)


def lll_reduce_fast(
    basis: list[list[int]],
    delta: float = 0.99,
    prec_bits: int | None = None,
) -> list[list[int]]:
    """Use C99+GMP LLL when available for >=6 rows, falling back to pure-Python LLL."""
    from research.factoring.native_lll import NATIVE_LLL_AVAILABLE, lll_gmp_c

    if NATIVE_LLL_AVAILABLE and len(basis) >= 6:
        return lll_gmp_c(basis, delta=delta, prec_bits=prec_bits)
    return lll_reduce_auto(basis, delta=delta)


def bkz_reduce_fast(
    basis: list[list[int]],
    beta: int = 12,
    max_tours: int = 4,
    delta: float = 0.99,
    prec_bits: int | None = None,
) -> list[list[int]]:
    """Use C99+GMP BKZ-beta when available for >=4 rows, falling back to LLL."""
    from research.factoring.native_lll import NATIVE_LLL_AVAILABLE, bkz_gmp_c

    if NATIVE_LLL_AVAILABLE and len(basis) >= 4:
        return bkz_gmp_c(
            basis, beta=beta, max_tours=max_tours, delta=delta, prec_bits=prec_bits
        )
    return lll_reduce_fast(basis, delta=delta, prec_bits=prec_bits)
