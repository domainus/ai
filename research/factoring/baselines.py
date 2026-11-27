"""Classical and experimental factoring baselines with a uniform FactorResult API."""

from __future__ import annotations

import math
import random
import signal
import time
from typing import Any

import sympy

from research.factoring.linalg_gf2 import solve_gf2_nullspace
from research.factoring.math_utils import (
    FactorResult,
    factor_complete,
    is_probable_prime,
    legendre_symbol,
    sieve_primes,
    tonelli_shanks,
    verify_factorization,
)


def _split_pollard_rho_brent(m: int, timeout_s: float) -> tuple[int | None, dict[str, Any], bool]:
    deadline = time.perf_counter() + timeout_s
    batch = 128
    iterations = 0
    for c in range(1, 64):
        y = (c + 1) % m
        r = 1
        q = 1
        g = 1
        x = y
        ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % m
            k = 0
            while k < r and g == 1:
                if time.perf_counter() >= deadline:
                    return None, {"iterations": iterations, "poly_c": c}, True
                ys = y
                lim = min(batch, r - k)
                for _ in range(lim):
                    y = (y * y + c) % m
                    diff = x - y
                    if diff < 0:
                        diff = -diff
                    q = (q * diff) % m
                iterations += lim
                g = math.gcd(q, m)
                k += batch
            r <<= 1
        if g == m:
            while True:
                ys = (ys * ys + c) % m
                diff = x - ys
                if diff < 0:
                    diff = -diff
                g = math.gcd(diff, m)
                iterations += 1
                if g > 1:
                    break
        if 1 < g < m:
            return g, {"iterations": iterations, "poly_c": c}, False
    return None, {"iterations": iterations}, False


def pollard_rho_brent(n: int, timeout_s: float = 30.0) -> FactorResult:
    """Brent's cycle-finding Pollard's rho with batched GCD."""
    return factor_complete(n, _split_pollard_rho_brent, timeout_s=timeout_s, algorithm="pollard_rho_brent")


def _split_pollard_pm1(m: int, timeout_s: float) -> tuple[int | None, dict[str, Any], bool]:
    deadline = time.perf_counter() + timeout_s
    stages = [(2_000, 50_000), (20_000, 400_000), (100_000, 2_000_000)]
    max_b2 = stages[-1][1]
    primes = sieve_primes(max_b2)
    a = 2 % m
    prev_b1 = 1
    p_idx = 0
    n_primes = len(primes)

    for stage_idx, (b1, b2) in enumerate(stages):
        if time.perf_counter() >= deadline:
            return None, {"stage": stage_idx}, True
        # Stage 1: raise a to p^e <= b1 for primes in (prev_b1, b1]
        # Re-raise existing primes below prev_b1 only if p^e crosses threshold
        if prev_b1 > 1:
            for p in primes:
                if p > prev_b1:
                    break
                # Compute highest power <= b1 that wasn't already multiplied (or simply recompute)
                pe = p
                while pe * p <= b1:
                    pe *= p
                old_pe = p
                while old_pe * p <= prev_b1:
                    old_pe *= p
                if pe > old_pe:
                    a = pow(a, pe // old_pe, m)
        while p_idx < n_primes and primes[p_idx] <= b1:
            p = primes[p_idx]
            pe = p
            while pe * p <= b1:
                pe *= p
            a = pow(a, pe, m)
            p_idx += 1
            if (p_idx & 255) == 0 and time.perf_counter() >= deadline:
                return None, {"stage": 1, "b1": b1}, True

        g = math.gcd(a - 1, m)
        if 1 < g < m:
            return g, {"stage": 1, "b1": b1}, False
        if g == m:
            return None, {"stage": 1, "b1": b1}, False

        # Stage 2: prime-gap stepping in (b1, b2]
        if p_idx < n_primes and primes[p_idx] <= b2:
            cur_p = primes[p_idx]
            cur_val = pow(a, cur_p, m)
            prod = (cur_val - 1) % m
            pow_cache: dict[int, int] = {}
            s2_idx = p_idx + 1
            while s2_idx < n_primes and primes[s2_idx] <= b2:
                diff = primes[s2_idx] - cur_p
                cur_p = primes[s2_idx]
                step = pow_cache.get(diff)
                if step is None:
                    step = pow(a, diff, m)
                    pow_cache[diff] = step
                cur_val = (cur_val * step) % m
                prod = (prod * (cur_val - 1)) % m
                if (s2_idx & 255) == 0:
                    g = math.gcd(prod, m)
                    if 1 < g < m:
                        return g, {"stage": 2, "b1": b1, "b2": b2}, False
                    if g == m:
                        break
                    if time.perf_counter() >= deadline:
                        return None, {"stage": 2, "b1": b1, "b2": b2}, True
                s2_idx += 1
            g = math.gcd(prod, m)
            if 1 < g < m:
                return g, {"stage": 2, "b1": b1, "b2": b2}, False

        prev_b1 = b1

    return None, {"stage": "exhausted", "b1": stages[-1][0], "b2": stages[-1][1]}, False


def pollard_pm1(n: int, timeout_s: float = 30.0) -> FactorResult:
    """Two-stage Pollard p-1 baseline."""
    return factor_complete(n, _split_pollard_pm1, timeout_s=timeout_s, algorithm="pollard_pm1")


def _split_squfof(m: int, timeout_s: float) -> tuple[int | None, dict[str, Any], bool]:
    deadline = time.perf_counter() + timeout_s
    multipliers = (1, 3, 5, 7, 11, 15, 21, 35, 55, 77, 105, 165, 231, 385, 1155)
    total_iters = 0

    for k in multipliers:
        if time.perf_counter() >= deadline:
            return None, {"iters": total_iters, "k": k}, True
        if k > 1:
            gk = math.gcd(k, m)
            if 1 < gk < m:
                return gk, {"iters": total_iters, "k": k}, False
            if gk == m:
                continue

        kn = k * m
        s = math.isqrt(kn)
        if s * s == kn:
            g = math.gcd(s, m)
            if 1 < g < m:
                return g, {"iters": total_iters, "k": k}, False
            continue

        P0 = s
        Q0 = 1
        Q1 = kn - s * s
        max_iters = max(2000, 4 * math.isqrt(2 * s))
        idx = 1

        for _ in range(max_iters):
            b = (s + P0) // Q1
            P1 = b * Q1 - P0
            Q2 = Q0 + b * (P0 - P1)
            P0 = P1
            Q0 = Q1
            Q1 = Q2
            idx += 1
            total_iters += 1

            if (total_iters & 4095) == 0 and time.perf_counter() >= deadline:
                return None, {"iters": total_iters, "k": k}, True

            if (idx & 1) == 0:
                r = math.isqrt(Q1)
                if r * r == Q1 and r > 1:
                    # Reverse cycle from square root form r
                    b_rev = (s - P0) // r
                    P_rev = b_rev * r + P0
                    Q0_rev = r
                    Q1_rev = (kn - P_rev * P_rev) // r
                    rev_limit = max_iters
                    for _ in range(rev_limit):
                        b_step = (s + P_rev) // Q1_rev
                        P_next = b_step * Q1_rev - P_rev
                        Q_next = Q0_rev + b_step * (P_rev - P_next)
                        total_iters += 1
                        if P_next == P_rev:
                            break
                        P_rev = P_next
                        Q0_rev = Q1_rev
                        Q1_rev = Q_next
                    g = math.gcd(m, Q1_rev)
                    if 1 < g < m:
                        return g, {"iters": total_iters, "k": k}, False

    return None, {"iters": total_iters}, False


def squfof(n: int, timeout_s: float = 30.0) -> FactorResult:
    """Shanks' Square Forms Factorization (Gower-Wagstaff multi-multiplier)."""
    return factor_complete(n, _split_squfof, timeout_s=timeout_s, algorithm="squfof")


def _split_ecm_montgomery(m: int, timeout_s: float) -> tuple[int | None, dict[str, Any], bool]:
    deadline = time.perf_counter() + timeout_s
    rng = random.Random(m & 0xFFFFFFFF)

    def xdbl(X: int, Z: int, a24: int) -> tuple[int, int]:
        u = (X + Z) % m
        u = (u * u) % m
        v = (X - Z) % m
        v = (v * v) % m
        diff = (u - v) % m
        return (u * v) % m, (diff * (v + a24 * diff)) % m

    def xadd(Xp: int, Zp: int, Xq: int, Zq: int, Xd: int, Zd: int) -> tuple[int, int]:
        u = ((Xp - Zp) * (Xq + Zq)) % m
        v = ((Xp + Zp) * (Xq - Zq)) % m
        add = (u + v) % m
        sub = (u - v) % m
        return (Zd * add * add) % m, (Xd * sub * sub) % m

    def xmul(k: int, X: int, Z: int, a24: int) -> tuple[int, int]:
        if k == 0:
            return 1, 0
        if k == 1:
            return X, Z
        r0 = (X, Z)
        r1 = xdbl(X, Z, a24)
        for bit in range(k.bit_length() - 2, -1, -1):
            if (k >> bit) & 1:
                r0 = xadd(r0[0], r0[1], r1[0], r1[1], X, Z)
                r1 = xdbl(r1[0], r1[1], a24)
            else:
                r1 = xadd(r0[0], r0[1], r1[0], r1[1], X, Z)
                r0 = xdbl(r0[0], r0[1], a24)
        return r0

    # Progressive (B1, B2) schedule across curves
    schedule = [
        (8, 2_000, 60_000),
        (16, 10_000, 300_000),
        (32, 40_000, 1_200_000),
        (64, 150_000, 4_500_000),
    ]
    max_b2 = schedule[-1][2]
    all_primes = sieve_primes(max_b2)
    D = 210  # BSGS stride = 2*3*5*7
    coprime_j = [j for j in range(1, D // 2) if math.gcd(j, D) == 1]

    curves_tried = 0
    for num_curves, b1, b2 in schedule:
        for _ in range(num_curves):
            if time.perf_counter() >= deadline:
                return None, {"curves": curves_tried, "b1": b1}, True
            curves_tried += 1
            sigma = rng.randrange(6, min(m - 1, 1 << 60))
            u = (sigma * sigma - 5) % m
            v = (4 * sigma) % m
            X = pow(u, 3, m)
            Z = pow(v, 3, m)
            a24_den = (16 * X * v) % m
            try:
                inv_den = pow(a24_den, -1, m)
            except ValueError:
                g = math.gcd(a24_den, m)
                if 1 < g < m:
                    return g, {"curves": curves_tried, "b1": b1}, False
                continue
            diff_vu = (v - u) % m
            a24 = (pow(diff_vu, 3, m) * ((3 * u + v) % m) * inv_den) % m

            # Stage 1
            p_idx = 0
            n_primes = len(all_primes)
            while p_idx < n_primes and all_primes[p_idx] <= b1:
                p = all_primes[p_idx]
                pe = p
                while pe * p <= b1:
                    pe *= p
                X, Z = xmul(pe, X, Z, a24)
                p_idx += 1
                if (p_idx & 63) == 0:
                    if Z == 0:
                        break
                    if time.perf_counter() >= deadline:
                        return None, {"curves": curves_tried, "b1": b1}, True

            g = math.gcd(Z, m)
            if 1 < g < m:
                return g, {"curves": curves_tried, "stage": 1, "b1": b1}, False
            if g == m:
                continue

            # Stage 2: BSGS with stride D = 210
            # Precompute baby steps j * P for j in [1..D/2) coprime to D
            P1 = (X, Z)
            P2 = xdbl(X, Z, a24)
            baby: dict[int, tuple[int, int]] = {1: P1}
            if D // 2 >= 2:
                baby[2] = P2
            prev_pt = P1
            cur_pt = P2
            for j in range(3, D // 2 + 1):
                nxt_pt = xadd(cur_pt[0], cur_pt[1], P1[0], P1[1], prev_pt[0], prev_pt[1])
                baby[j] = nxt_pt
                prev_pt, cur_pt = cur_pt, nxt_pt

            # Compute D * P for giant steps
            DP = xmul(D, X, Z, a24)
            k_min = max(1, (b1 - D // 2) // D)
            k_max = (b2 + D // 2) // D
            Q_prev = xmul(max(0, k_min - 1) * D, X, Z, a24) if k_min > 1 else (1, 0)
            Q_cur = xmul(k_min * D, X, Z, a24)

            # Collect prime offsets grouped by giant step k
            acc = 1
            step_count = 0
            cur_k = k_min
            while p_idx < n_primes and all_primes[p_idx] <= b2:
                q = all_primes[p_idx]
                p_idx += 1
                # Find k, j such that q = k*D + j or k*D - j with 1 <= j < D/2
                rem = q % D
                if rem <= D // 2:
                    target_k = q // D
                    j = rem
                else:
                    target_k = q // D + 1
                    j = D - rem
                if j == 0 or j not in baby:
                    continue
                while cur_k < target_k:
                    Q_next = xadd(Q_cur[0], Q_cur[1], DP[0], DP[1], Q_prev[0], Q_prev[1])
                    Q_prev, Q_cur = Q_cur, Q_next
                    cur_k += 1
                    step_count += 1
                    if (step_count & 31) == 0 and time.perf_counter() >= deadline:
                        return None, {"curves": curves_tried, "stage": 2, "b1": b1}, True
                Bj = baby[j]
                acc = (acc * ((Q_cur[0] * Bj[1] - Bj[0] * Q_cur[1]) % m)) % m
                if (p_idx & 63) == 0:
                    g = math.gcd(acc, m)
                    if 1 < g < m:
                        return g, {"curves": curves_tried, "stage": 2, "b1": b1, "b2": b2}, False
                    if g == m:
                        break
            g = math.gcd(acc, m)
            if 1 < g < m:
                return g, {"curves": curves_tried, "stage": 2, "b1": b1, "b2": b2}, False

    return None, {"curves": curves_tried}, False


def ecm_montgomery(n: int, timeout_s: float = 30.0) -> FactorResult:
    """Elliptic Curve Method with Montgomery (X:Z) arithmetic and BSGS Stage 2."""
    return factor_complete(n, _split_ecm_montgomery, timeout_s=timeout_s, algorithm="ecm_montgomery")


def _split_qs_basic_exact(m: int, timeout_s: float) -> tuple[int | None, dict[str, Any], bool]:
    """Single-polynomial textbook Quadratic Sieve (no multiplier, no 1LP/2LP, no SGE)."""
    import numpy as np

    deadline = time.perf_counter() + timeout_s
    ln_m = math.log(m)
    ln_ln_m = math.log(max(ln_m, 2.0))
    B = max(220, int(1.4 * math.exp(0.55 * math.sqrt(ln_m * ln_ln_m))))

    primes = sieve_primes(B)
    fb: list[int] = [2]
    roots: list[int] = [1]
    for p in primes[1:]:
        if m % p == 0:
            return p, {"fb_size": len(fb)}, False
        if legendre_symbol(m, p) == 1:
            fb.append(p)
            roots.append(tonelli_shanks(m, p))

    fb_size = len(fb)
    target_rels = fb_size + 8
    s_root = math.isqrt(m) + 1
    chunk_len = max(4096, min(65536, fb_size * 48))

    fb_arr = np.array(fb[1:], dtype=np.int64)
    roots_arr = np.array(roots[1:], dtype=np.int64)
    log_scale = 8
    log_p = np.round(np.log2(fb_arr) * log_scale).astype(np.uint16)
    fudge_bits = 2.2 * math.log2(fb[-1])

    relations: list[tuple[int, int, int]] = []  # (X, mask, abs_val)
    seen_x: set[int] = set()
    sieve_buf = np.empty(chunk_len, dtype=np.uint16)

    def _process_chunk(x_start: int, length: int) -> None:
        sieve_buf[:length].fill(0)
        x_end = x_start + length - 1
        q0 = (s_root + x_start) ** 2 - m
        q1 = (s_root + x_end) ** 2 - m
        q_max = max(abs(q0), abs(q1), 2)
        thresh = max(0, int(round((math.log2(q_max) - fudge_bits) * log_scale)))

        if ((s_root + x_start) ^ m) & 1 == 0:
            sieve_buf[0:length:2] += log_scale
        else:
            sieve_buf[1:length:2] += log_scale

        for idx in range(len(fb_arr)):
            p = int(fb_arr[idx])
            t = int(roots_arr[idx])
            lp = int(log_p[idx])
            r1 = (t - s_root - x_start) % p
            r2 = (-t - s_root - x_start) % p
            sieve_buf[r1:length:p] += lp
            if r2 != r1:
                sieve_buf[r2:length:p] += lp

        cands = np.flatnonzero(sieve_buf[:length] >= thresh)
        for c_off in cands.tolist():
            x = x_start + c_off
            X = (s_root + x) % m
            x_key = min(X, m - X)
            if x_key in seen_x:
                continue
            val = (s_root + x) ** 2 - m
            if val == 0:
                continue
            abs_val = -val if val < 0 else val
            mask = 1 if val < 0 else 0
            rem = abs_val
            tz = (rem & -rem).bit_length() - 1
            if tz:
                rem >>= tz
                if tz & 1:
                    mask |= 2
            for j in range(1, fb_size):
                p = fb[j]
                if rem % p == 0:
                    exp_odd = 0
                    while rem % p == 0:
                        rem //= p
                        exp_odd ^= 1
                    if exp_odd:
                        mask |= 1 << (j + 1)
                if rem == 1:
                    break
            if rem == 1:
                seen_x.add(x_key)
                relations.append((X, mask, abs_val))
                if len(relations) >= target_rels:
                    return

    offset = 0
    while len(relations) < target_rels:
        if time.perf_counter() >= deadline:
            return None, {"fb_size": fb_size, "relations": len(relations)}, True
        _process_chunk(offset, chunk_len)
        if len(relations) >= target_rels:
            break
        if offset > 0:
            _process_chunk(-offset - chunk_len, chunk_len)
        else:
            _process_chunk(-chunk_len, chunk_len)
        offset += chunk_len

    masks = [r[1] for r in relations]
    for dep in solve_gf2_nullspace(masks, use_sge=False):
        if time.perf_counter() >= deadline:
            return None, {"fb_size": fb_size, "relations": len(relations)}, True
        X_prod = 1
        exps = [0] * fb_size
        for idx in dep:
            x_i, _, rem = relations[idx]
            X_prod = (X_prod * x_i) % m
            tz = (rem & -rem).bit_length() - 1
            if tz:
                rem >>= tz
                exps[0] += tz
            for j in range(1, fb_size):
                p = fb[j]
                if rem % p == 0:
                    cnt = 0
                    while rem % p == 0:
                        rem //= p
                        cnt += 1
                    exps[j] += cnt
                if rem == 1:
                    break
        Y_prod = 1
        for j, e in enumerate(exps):
            if e:
                Y_prod = (Y_prod * pow(fb[j], e >> 1, m)) % m
        g = math.gcd(X_prod - Y_prod, m)
        if 1 < g < m:
            return g, {"fb_size": fb_size, "relations": len(relations)}, False
        g = math.gcd(X_prod + Y_prod, m)
        if 1 < g < m:
            return g, {"fb_size": fb_size, "relations": len(relations)}, False

    return None, {"fb_size": fb_size, "relations": len(relations)}, False


def qs_basic(n: int, timeout_s: float = 30.0) -> FactorResult:
    """Single-polynomial textbook Quadratic Sieve baseline (no multiplier/1LP/SGE)."""
    return factor_complete(n, _split_qs_basic_exact, timeout_s=timeout_s, algorithm="qs_basic")


def _lll_reduce(basis: list[list[int]], delta: float = 0.99) -> list[list[int]]:
    """Incremental O(n^3) LLL lattice basis reduction on integer matrices."""
    n_rows = len(basis)
    n_cols = len(basis[0])
    B = [row[:] for row in basis]
    ortho: list[list[float]] = [[0.0] * n_cols for _ in range(n_rows)]
    mu: list[list[float]] = [[0.0] * n_rows for _ in range(n_rows)]
    norm_sq: list[float] = [0.0] * n_rows

    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def _recompute_gs(start: int = 0) -> None:
        for i in range(start, n_rows):
            v = [float(x) for x in B[i]]
            mu_i = mu[i]
            for j in range(i):
                denom = norm_sq[j]
                mu_ij = _dot(v, ortho[j]) / denom if denom > 1e-18 else 0.0
                mu_i[j] = mu_ij
                oj = ortho[j]
                if mu_ij != 0.0:
                    for c in range(n_cols):
                        v[c] -= mu_ij * oj[c]
            ortho[i] = v
            norm_sq[i] = _dot(v, v)

    _recompute_gs(0)
    k = 1
    while k < n_rows:
        mu_k = mu[k]
        bk = B[k]
        for j in range(k - 1, -1, -1):
            mu_kj = mu_k[j]
            if abs(mu_kj) > 0.5:
                q = int(round(mu_kj))
                if q != 0:
                    bj = B[j]
                    for c in range(n_cols):
                        bk[c] -= q * bj[c]
                    mu_k[j] -= q
                    mu_j = mu[j]
                    for i in range(j):
                        mu_k[i] -= q * mu_j[i]
        lhs = norm_sq[k]
        mu_kk1 = mu_k[k - 1]
        rhs = (delta - mu_kk1 * mu_kk1) * norm_sq[k - 1]
        if lhs >= rhs - 1e-12:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            _recompute_gs(max(0, k - 1))
            k = max(k - 1, 1)
    return B


def _split_schnorr_lattice(m: int, timeout_s: float) -> tuple[int | None, dict[str, Any], bool]:
    """Experimental Schnorr-style CVP/LLL prime-logarithm smooth-relation harvester."""
    deadline = time.perf_counter() + timeout_s
    bits = m.bit_length()
    ln_m = math.log(m)
    ln_ln_m = math.log(max(ln_m, 2.0))

    # Lattice dimension d scales gently with bit-length; check FB is larger for |u - v*m|
    d = max(8, min(20, bits // 4))
    B_check = max(300, int(1.5 * math.exp(0.52 * math.sqrt(ln_m * ln_ln_m))))
    fb = sieve_primes(B_check)
    if len(fb) <= d + 2:
        fb = sieve_primes(max(B_check, 300))
    fb_size = len(fb)
    pool_limit = min(fb_size, max(3 * d, 28))
    target_rels = fb_size + 6

    rng = random.Random(m & 0xFFFFFFFF)
    # Scaling weights for Schnorr Kannan-embedding lattice (kept safely in float64 GS range)
    base_alpha_shift = max(24, min(36, d * 2 + 4))
    diag_scale = max(3, round(math.sqrt(ln_m) * 0.7))

    relations: list[tuple[int, int, list[int]]] = []  # (u_mod, mask, exps)
    seen_pairs: set[tuple[int, int]] = set()
    lll_calls = 0
    candidates_tested = 0

    def _try_candidate(exps_uv: list[int], lat_fb_indices: list[int]) -> int | None:
        nonlocal candidates_tested
        candidates_tested += 1
        if max((abs(e) for e in exps_uv), default=0) > 32:
            return None
        u = 1
        v = 1
        u_exps = [0] * fb_size
        for i, e in enumerate(exps_uv):
            fb_i = lat_fb_indices[i]
            p = fb[fb_i]
            if e > 0:
                u *= pow(p, e)
                u_exps[fb_i] += e
            elif e < 0:
                v *= pow(p, -e)
            if u.bit_length() > bits * 3 or v.bit_length() > bits * 3:
                return None
        if u == 1 and v == 1:
            return None
        diff = u - v * m
        if diff == 0:
            g = math.gcd(u, m)
            if 1 < g < m:
                return g
            return None
        sign_neg = 1 if diff < 0 else 0
        rem = -diff if diff < 0 else diff
        if rem.bit_length() > bits * 3:
            return None

        r_exps = u_exps[:]
        # Trial divide rem over FB
        tz = (rem & -rem).bit_length() - 1
        if tz:
            rem >>= tz
            r_exps[0] += tz
        for j in range(1, fb_size):
            p = fb[j]
            if rem % p == 0:
                cnt = 0
                while rem % p == 0:
                    rem //= p
                    cnt += 1
                r_exps[j] += cnt
            if rem == 1:
                break
        if rem == 1:
            u_mod = u % m
            r_abs = -diff if diff < 0 else diff
            key = (u_mod, r_abs % m)
            if key not in seen_pairs:
                seen_pairs.add(key)
                # Build GF(2) mask: bit 0 is sign, bit j+1 is parity of u*|r| at fb[j]
                mask = sign_neg
                for j, cnt in enumerate(r_exps):
                    if cnt & 1:
                        mask |= 1 << (j + 1)
                relations.append((r_abs % m, mask, r_exps))
        return None

    round_idx = 0
    while len(relations) < target_rels:
        if time.perf_counter() >= deadline:
            hit_rate = len(relations) / max(1, candidates_tested)
            return None, {
                "lattice_dim": d,
                "fb_size": fb_size,
                "lll_calls": lll_calls,
                "candidates_tested": candidates_tested,
                "relations_found": len(relations),
                "smooth_hit_rate": hit_rate,
            }, True

        # Keep smallest 4 primes [2, 3, 5, 7] and sample d - 4 distinct primes from FB pool
        if round_idx == 0:
            lat_fb_indices = list(range(d))
        else:
            extra_pool = list(range(4, pool_limit))
            lat_fb_indices = [0, 1, 2, 3] + sorted(rng.sample(extra_pool, d - 4))

        alpha_scale = int((1 << base_alpha_shift) * (0.85 + 0.30 * rng.random()))
        basis: list[list[int]] = []
        perm = list(range(d))
        if round_idx > 0:
            rng.shuffle(perm)
        col_weights = [0] * d
        for p_idx in perm:
            p = fb[lat_fb_indices[p_idx]]
            row = [0] * (d + 2)
            w = diag_scale if round_idx == 0 else rng.randint(diag_scale, diag_scale * 5)
            col_weights[p_idx] = w
            row[p_idx] = w
            row[d + 1] = round(alpha_scale * math.log(p))
            basis.append(row)
        target_row = [0] * (d + 2)
        target_row[d] = diag_scale
        target_row[d + 1] = round(alpha_scale * ln_m)
        basis.append(target_row)

        reduced = _lll_reduce(basis, delta=0.99)
        lll_calls += 1
        round_idx += 1

        non_target_vecs: list[list[int]] = [r for r in reduced if r[d] == 0]

        def _row_to_exps(r_vec: list[int], flip: int = 1) -> list[int]:
            return [flip * (r_vec[i] // col_weights[i]) if col_weights[i] else 0 for i in range(d)]

        # Test all reduced vectors that include +-1 * target, plus small sums with short lattice vectors
        for r in reduced:
            if abs(r[d]) == diag_scale:
                sgn = 1 if r[d] > 0 else -1
                exps = _row_to_exps(r, flip=-sgn)
                fac = _try_candidate(exps, lat_fb_indices)
                if fac is not None:
                    return fac, {
                        "lattice_dim": d,
                        "fb_size": fb_size,
                        "lll_calls": lll_calls,
                        "candidates_tested": candidates_tested,
                        "relations_found": len(relations),
                        "smooth_hit_rate": len(relations) / max(1, candidates_tested),
                    }, False
                for r2 in non_target_vecs[: min(6, len(non_target_vecs))]:
                    for step in (1, -1):
                        comb = [r[c] + step * r2[c] for c in range(d)]
                        exps2 = _row_to_exps(comb, flip=-sgn)
                        fac = _try_candidate(exps2, lat_fb_indices)
                        if fac is not None:
                            return fac, {
                                "lattice_dim": d,
                                "fb_size": fb_size,
                                "lll_calls": lll_calls,
                                "candidates_tested": candidates_tested,
                                "relations_found": len(relations),
                                "smooth_hit_rate": len(relations) / max(1, candidates_tested),
                            }, False
                        if len(relations) >= target_rels:
                            break
                    if len(relations) >= target_rels:
                        break
            if len(relations) >= target_rels:
                break

    masks = [r[1] for r in relations]
    for dep in solve_gf2_nullspace(masks, use_sge=True):
        if time.perf_counter() >= deadline:
            break
        Y_prod = 1
        exps_sum = [0] * fb_size
        for idx in dep:
            r_mod, _, r_exps = relations[idx]
            Y_prod = (Y_prod * r_mod) % m
            for j, c in enumerate(r_exps):
                if c:
                    exps_sum[j] += c
        X_prod = 1
        for j, e in enumerate(exps_sum):
            if e:
                X_prod = (X_prod * pow(fb[j], e >> 1, m)) % m
        g = math.gcd(X_prod - Y_prod, m)
        if 1 < g < m:
            return g, {
                "lattice_dim": d,
                "fb_size": fb_size,
                "lll_calls": lll_calls,
                "candidates_tested": candidates_tested,
                "relations_found": len(relations),
                "smooth_hit_rate": len(relations) / max(1, candidates_tested),
            }, False
        g = math.gcd(X_prod + Y_prod, m)
        if 1 < g < m:
            return g, {
                "lattice_dim": d,
                "fb_size": fb_size,
                "lll_calls": lll_calls,
                "candidates_tested": candidates_tested,
                "relations_found": len(relations),
                "smooth_hit_rate": len(relations) / max(1, candidates_tested),
            }, False

    return None, {
        "lattice_dim": d,
        "fb_size": fb_size,
        "lll_calls": lll_calls,
        "candidates_tested": candidates_tested,
        "relations_found": len(relations),
        "smooth_hit_rate": len(relations) / max(1, candidates_tested),
    }, time.perf_counter() >= deadline


def schnorr_lattice(n: int, timeout_s: float = 30.0) -> FactorResult:
    """Experimental Schnorr-style LLL prime-logarithm smooth-relation harvester."""
    return factor_complete(n, _split_schnorr_lattice, timeout_s=timeout_s, algorithm="schnorr_lattice")


class _TimeoutError(Exception):
    pass


def sympy_factorint(n: int, timeout_s: float = 30.0) -> FactorResult:
    """External reference baseline wrapping sympy.factorint with a SIGALRM timeout guard."""
    t0 = time.perf_counter()
    if n < 2:
        raise ValueError("n must be >= 2")

    def _on_alarm(signum: int, frame: Any) -> None:
        raise _TimeoutError()

    old_handler = None
    use_signal = False
    try:
        old_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, timeout_s))
        use_signal = True
    except ValueError:
        use_signal = False

    factors: dict[int, int] | None = None
    timed_out = False
    try:
        factors = sympy.factorint(n)
    except _TimeoutError:
        timed_out = True
    finally:
        if use_signal:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)

    elapsed = time.perf_counter() - t0
    if timed_out or factors is None:
        return FactorResult(
            n=n,
            factors=None,
            elapsed_s=elapsed,
            solved=False,
            timed_out=True,
            algorithm="sympy_factorint",
            stats={},
        )
    ok = verify_factorization(n, factors)
    return FactorResult(
        n=n,
        factors=factors if ok else None,
        elapsed_s=elapsed,
        solved=ok,
        timed_out=False,
        algorithm="sympy_factorint",
        stats={},
    )
