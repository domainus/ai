"""Classical Titans, Universal Scaling Falsifier, & Algebraic Smoothness / GNFS Poly Lab.

Part 1 (Classical Titans + Scaling Falsifier):
- Schnorr-Lenstra Binary Quadratic Form Class Group factoring (`class_group_factor`)
- Bit-adaptive Montgomery Elliptic Curve Method (`ecm_titans_factor`)
- Universal empirical Scaling Falsifier (`falsify_scaling_claim`) calibrated on real
  polynomial-time modular exponentiation (`calibrate_falsifier_polynomial_control`)
- Controlled balanced-RSA scaling ladder (`run_titans_scaling_suite`) across
  Pollard rho, SQUFOF, Class Group, ECM, and APEX-SIQS Native + Unbalanced contrast

Part 2 (Algebraic Smoothness & GNFS Polynomial Selection Lab):
- Dickman rho(u) asymptotic smoothness engine vs live QS / KS-SIQS rates
- Exact Bareiss integer Sylvester resultant & Murphy alpha(F) root-property scorer
- Base-m, Kleinjung-style smooth-a_d + rotated (1,3), and C99 GMP-LLL (2,2)/(3,3) pairs
- Vectorized 2D line sieve with exact trial-division verification + Smooth-Input probe
"""

from __future__ import annotations

import math
import random
import statistics
import time
from typing import Any

import numpy as np

from research.factoring.apex_siqs import apex_siqs_native, choose_multiplier
from research.factoring.baselines import pollard_rho_brent, squfof
from research.factoring.lll_bigint import lll_reduce_auto
from research.factoring.math_utils import (
    FactorResult,
    _integer_kth_root,
    factor_complete,
    generate_balanced_semiprime,
    is_probable_prime,
    legendre_symbol,
    random_prime,
    sieve_primes,
    tonelli_shanks,
    verify_factorization,
)
from research.factoring.native_lll import NATIVE_LLL_AVAILABLE, lll_gmp_c


_PRIMES_CACHE: dict[int, list[int]] = {}
_DICKMAN_TABLE: np.ndarray | None = None
_DICKMAN_STEP: float = 0.005
_DICKMAN_MAX_U: float = 12.0


def _get_primes(limit: int) -> list[int]:
    """Return cached primes <= limit."""
    res = _PRIMES_CACHE.get(limit)
    if res is None:
        res = sieve_primes(limit)
        _PRIMES_CACHE[limit] = res
    return res


def _xgcd(a: int, b: int) -> tuple[int, int, int]:
    """Return (g, x, y) with a*x + b*y == g = gcd(a, b) >= 0."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def _lll_exact(basis: list[list[int]], prec_bits: int) -> list[list[int]]:
    """Run C99 GMP-LLL (exact multi-precision) when available, else Python fallback."""
    if NATIVE_LLL_AVAILABLE and len(basis) >= 2:
        return lll_gmp_c(basis, delta=0.99, prec_bits=prec_bits)
    return lll_reduce_auto(basis, delta=0.99)


# ---------------------------------------------------------------------------
# Section 1: Binary Quadratic Form Class Group Engine (Schnorr-Lenstra)
# ---------------------------------------------------------------------------


def qf_identity(delta: int) -> tuple[int, int, int]:
    """Return the principal identity form in Cl(delta) for negative discriminant delta."""
    if (delta & 3) == 1:
        return (1, 1, (1 - delta) >> 2)
    return (1, 0, (-delta) >> 2)


def qf_reduce(a: int, b: int, c: int) -> tuple[int, int, int]:
    """Gauss-reduce a positive-definite binary quadratic form (a, b, c)."""
    while True:
        if a > c or (a == c and b < 0):
            a, b, c = c, -b, a
        if -a < b <= a:
            return (a, b, c)
        two_a = a << 1
        r = b % two_a
        if r > a:
            r -= two_a
        q = (b - r) // two_a
        c = c - q * (b - a * q)
        b = r


def qf_compose(
    f1: tuple[int, int, int],
    f2: tuple[int, int, int],
    delta: int,
) -> tuple[int, int, int]:
    """Compose and reduce two forms f1, f2 of negative discriminant delta (Shanks)."""
    a1, b1, c1 = f1
    a2, b2, c2 = f2
    if a1 > a2:
        a1, b1, c1, a2, b2, c2 = a2, b2, c2, a1, b1, c1
    s = (b1 + b2) >> 1
    n = (b2 - b1) >> 1
    d1, _u, v = _xgcd(a1, a2)
    if d1 == 1:
        d = 1
        V, W = v, 0
    else:
        d, x1, w = _xgcd(d1, s)
        V = x1 * v
        W = w
    m = a1 // d
    a2d = a2 // d
    t = (V * n + W * c2) % m
    a3 = m * a2d
    b3 = b2 - 2 * a2d * t
    c3 = (b3 * b3 - delta) // (4 * a3)
    return qf_reduce(a3, b3, c3)


def qf_square(f: tuple[int, int, int], delta: int) -> tuple[int, int, int]:
    """Square and reduce a form f of negative discriminant delta."""
    a, b, c = f
    d, _x, w = _xgcd(a, b)
    m = a // d
    t = (w * c) % m
    a3 = m * m
    b3 = b - 2 * m * t
    c3 = (b3 * b3 - delta) // (4 * a3)
    return qf_reduce(a3, b3, c3)


def qf_pow(
    f: tuple[int, int, int],
    exp: int,
    delta: int,
) -> tuple[tuple[int, int, int], int]:
    """Compute f^exp in Cl(delta), returning (result_form, compositions_done)."""
    ident = qf_identity(delta)
    if exp == 0:
        return ident, 0
    res = ident
    base = qf_reduce(*f)
    comps = 0
    for bit in range(exp.bit_length()):
        if (exp >> bit) & 1:
            res = qf_compose(res, base, delta)
            comps += 1
        if bit + 1 < exp.bit_length():
            base = qf_square(base, delta)
            comps += 1
    return res, comps


def qf_extract_ambiguous_factor(f: tuple[int, int, int], m: int) -> int | None:
    """Extract a nontrivial divisor of m from an ambiguous form in Cl(-k*m)."""
    a, b, c = f
    if a <= 1 and b == 1:
        return None
    if b != 0 and b != a and a != c:
        return None
    for cand in (a, c, 4 * c - a, 2 * a - b, 2 * a + b):
        if cand != 0:
            g = math.gcd(abs(cand), m)
            if 1 < g < m:
                return g
    return None


def _is_odd_squarefree(k: int) -> bool:
    """Return True if odd positive integer k has no squared prime factor <= 97."""
    for p in _get_primes(97):
        if p == 2:
            continue
        if p * p > k:
            return True
        if k % (p * p) == 0:
            return False
    return True


def _split_class_group(m: int, timeout_s: float) -> tuple[int | None, dict[str, Any], bool]:
    """Schnorr-Lenstra class-group factorization using Stage 1 + prime-gap Stage 2."""
    deadline = time.perf_counter() + timeout_s
    bits = m.bit_length()
    ln_h = max(1.5, 0.5 * bits * math.log(2.0))
    b1_base = max(30, int(round(1.6 * math.exp(0.62 * math.sqrt(ln_h * math.log(max(ln_h, 2.0)))))))
    b2_base = b1_base * 18

    small_gen_primes = _get_primes(127)
    max_b2_limit = min(450_000, max(20_000, b2_base * 8))
    all_primes = _get_primes(max_b2_limit)
    e2_steps = max(20, bits // 3)

    compositions = 0
    disc_tried = 0
    k = 1 if ((-m) & 3) == 1 else 3
    cur_b1, cur_b2 = b1_base, b2_base
    stage1_cache: dict[int, int] = {}

    def _stage1_odd_prod(b1: int) -> int:
        cached = stage1_cache.get(b1)
        if cached is not None:
            return cached
        prod = 1
        for p in all_primes:
            if p > b1:
                break
            if p == 2:
                continue
            pe = p
            while pe * p <= b1:
                pe *= p
            prod *= pe
        stage1_cache[b1] = prod
        return prod

    while time.perf_counter() < deadline:
        gk = math.gcd(k, m)
        if 1 < gk < m:
            return gk, {"discriminants_tried": disc_tried, "compositions": compositions, "stage": 0}, False
        if gk == m or not _is_odd_squarefree(k):
            k += 4
            continue

        disc_tried += 1
        if disc_tried > 1 and (disc_tried % 14) == 0:
            cur_b1 = min(120_000, cur_b1 * 2)
            cur_b2 = min(max_b2_limit, int(cur_b2 * 2.2))

        delta = -k * m
        ident = qf_identity(delta)
        s1_exp = _stage1_odd_prod(cur_b1)

        # Build up to 2 reduced prime forms for distinct generator orbits on delta
        gens: list[tuple[int, int, int]] = []
        for p in small_gen_primes:
            if len(gens) >= 2:
                break
            if delta % p == 0:
                gp = math.gcd(p, m)
                if 1 < gp < m:
                    return gp, {"discriminants_tried": disc_tried, "compositions": compositions}, False
                continue
            if p == 2:
                if (delta & 7) != 1:
                    continue
                b = 1
            else:
                if legendre_symbol(delta, p) != 1:
                    continue
                r0 = tonelli_shanks(delta, p)
                b = r0 if (r0 & 1) else (p - r0)
            c = (b * b - delta) // (4 * p)
            g_form = qf_reduce(p, b, c)
            if g_form != ident:
                gens.append(g_form)

        if not gens:
            k += 4
            continue

        # Stage 1 on primary generator
        g0 = gens[0]
        h0, comps = qf_pow(g0, s1_exp, delta)
        compositions += comps
        if time.perf_counter() >= deadline:
            return None, {"discriminants_tried": disc_tried, "compositions": compositions, "b1": cur_b1}, True

        # Check 2-Sylow chain from h0
        found_order2 = False
        cur = h0
        for _ in range(e2_steps):
            if cur == ident:
                found_order2 = True
                break
            nxt = qf_square(cur, delta)
            compositions += 1
            if nxt == ident:
                fac = qf_extract_ambiguous_factor(cur, m)
                if fac is not None:
                    return fac, {
                        "discriminants_tried": disc_tried,
                        "compositions": compositions,
                        "stage": 1,
                        "b1": cur_b1,
                    }, False
                found_order2 = True
                break
            cur = nxt

        if found_order2 and len(gens) > 1:
            # Retry Stage 1 with secondary generator in case first split k cleanly instead of m
            h1, c1 = qf_pow(gens[1], s1_exp, delta)
            compositions += c1
            cur1 = h1
            for _ in range(e2_steps):
                if cur1 == ident:
                    break
                nxt1 = qf_square(cur1, delta)
                compositions += 1
                if nxt1 == ident:
                    fac = qf_extract_ambiguous_factor(cur1, m)
                    if fac is not None:
                        return fac, {
                            "discriminants_tried": disc_tried,
                            "compositions": compositions,
                            "stage": 1,
                            "b1": cur_b1,
                        }, False
                    break
                cur1 = nxt1
            k += 4
            continue

        # Stage 2: prime-gap stepping on H = h0^(2^e2)
        if cur != ident:
            H = cur
            pow_cache: dict[int, tuple[int, int, int]] = {}
            q_prev = 0
            q_val = None
            idx_p = 0
            n_ap = len(all_primes)
            while idx_p < n_ap and all_primes[idx_p] <= cur_b1:
                idx_p += 1
            if idx_p < n_ap and all_primes[idx_p] <= cur_b2:
                q_prev = all_primes[idx_p]
                q_val, cq = qf_pow(H, q_prev, delta)
                compositions += cq
                idx_p += 1
                while idx_p < n_ap and all_primes[idx_p] <= cur_b2:
                    if q_val == ident:
                        break
                    q = all_primes[idx_p]
                    diff = q - q_prev
                    step_f = pow_cache.get(diff)
                    if step_f is None:
                        step_f, cs = qf_pow(H, diff, delta)
                        compositions += cs
                        pow_cache[diff] = step_f
                    q_val = qf_compose(q_val, step_f, delta)
                    compositions += 1
                    q_prev = q
                    idx_p += 1
                    if q_val == ident:
                        for gen_base in gens:
                            w, cw = qf_pow(gen_base, s1_exp * q, delta)
                            compositions += cw
                            cw_cur = w
                            for _ in range(e2_steps):
                                if cw_cur == ident:
                                    break
                                cw_nxt = qf_square(cw_cur, delta)
                                compositions += 1
                                if cw_nxt == ident:
                                    fac = qf_extract_ambiguous_factor(cw_cur, m)
                                    if fac is not None:
                                        return fac, {
                                            "discriminants_tried": disc_tried,
                                            "compositions": compositions,
                                            "stage": 2,
                                            "b1": cur_b1,
                                            "b2": cur_b2,
                                        }, False
                                    break
                                cw_cur = cw_nxt
                        break
                    if (idx_p & 127) == 0 and time.perf_counter() >= deadline:
                        return None, {
                            "discriminants_tried": disc_tried,
                            "compositions": compositions,
                            "stage": 2,
                            "b1": cur_b1,
                            "b2": cur_b2,
                        }, True

        k += 4

    return None, {"discriminants_tried": disc_tried, "compositions": compositions}, True


def class_group_factor(n: int, timeout_s: float = 30.0) -> FactorResult:
    """Factor n using Schnorr-Lenstra binary quadratic form class groups."""
    return factor_complete(n, _split_class_group, timeout_s=timeout_s, algorithm="class_group_factor")


# ---------------------------------------------------------------------------
# Section 2: Bit-Adaptive Montgomery ECM Titan
# ---------------------------------------------------------------------------


def _split_ecm_adaptive(m: int, timeout_s: float) -> tuple[int | None, dict[str, Any], bool]:
    """Montgomery (X:Z) ECM with bit-adaptive Stage 1/2 bounds and curve muls counter."""
    deadline = time.perf_counter() + timeout_s
    rng = random.Random(m & 0xFFFFFFFF)
    bits = m.bit_length()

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

    ln_p = max(1.5, 0.5 * bits * math.log(2.0))
    b1_0 = max(45, int(round(2.4 * math.exp(0.72 * math.sqrt(ln_p * math.log(max(ln_p, 2.0)))))))
    b2_0 = b1_0 * 22
    schedule = [
        (10, b1_0, b2_0),
        (20, min(150_000, b1_0 * 3), min(4_500_000, b2_0 * 3)),
        (36, min(200_000, b1_0 * 10), min(6_000_000, b2_0 * 10)),
        (64, min(300_000, b1_0 * 30), min(9_000_000, b2_0 * 30)),
    ]

    max_b2 = schedule[-1][2]
    all_primes = _get_primes(max_b2)
    D = 210
    curves_tried = 0
    curve_muls = 0

    for num_curves, b1, b2 in schedule:
        for _ in range(num_curves):
            if time.perf_counter() >= deadline:
                return None, {"curves": curves_tried, "curve_muls": curve_muls, "b1": b1}, True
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
                    return g, {"curves": curves_tried, "curve_muls": curve_muls, "b1": b1}, False
                continue
            diff_vu = (v - u) % m
            a24 = (pow(diff_vu, 3, m) * ((3 * u + v) % m) * inv_den) % m

            p_idx = 0
            n_primes = len(all_primes)
            while p_idx < n_primes and all_primes[p_idx] <= b1:
                p = all_primes[p_idx]
                pe = p
                while pe * p <= b1:
                    pe *= p
                X, Z = xmul(pe, X, Z, a24)
                curve_muls += pe.bit_length()
                p_idx += 1
                if (p_idx & 63) == 0:
                    if Z == 0:
                        break
                    if time.perf_counter() >= deadline:
                        return None, {"curves": curves_tried, "curve_muls": curve_muls, "b1": b1}, True

            g = math.gcd(Z, m)
            if 1 < g < m:
                return g, {"curves": curves_tried, "curve_muls": curve_muls, "stage": 1, "b1": b1}, False
            if g == m:
                continue

            P1 = (X, Z)
            P2 = xdbl(X, Z, a24)
            baby: dict[int, tuple[int, int]] = {1: P1, 2: P2}
            prev_pt, cur_pt = P1, P2
            for j in range(3, D // 2 + 1):
                nxt_pt = xadd(cur_pt[0], cur_pt[1], P1[0], P1[1], prev_pt[0], prev_pt[1])
                baby[j] = nxt_pt
                prev_pt, cur_pt = cur_pt, nxt_pt
                curve_muls += 1

            DP = xmul(D, X, Z, a24)
            k_min = max(1, (b1 - D // 2) // D)
            Q_prev = xmul(max(0, k_min - 1) * D, X, Z, a24) if k_min > 1 else (1, 0)
            Q_cur = xmul(k_min * D, X, Z, a24)
            acc = 1
            step_count = 0
            cur_k = k_min
            while p_idx < n_primes and all_primes[p_idx] <= b2:
                q = all_primes[p_idx]
                p_idx += 1
                rem = q % D
                if rem <= D // 2:
                    target_k, j = q // D, rem
                else:
                    target_k, j = q // D + 1, D - rem
                if j == 0 or j not in baby:
                    continue
                while cur_k < target_k:
                    Q_next = xadd(Q_cur[0], Q_cur[1], DP[0], DP[1], Q_prev[0], Q_prev[1])
                    Q_prev, Q_cur = Q_cur, Q_next
                    cur_k += 1
                    step_count += 1
                    curve_muls += 1
                    if (step_count & 31) == 0 and time.perf_counter() >= deadline:
                        return None, {"curves": curves_tried, "curve_muls": curve_muls, "stage": 2, "b1": b1}, True
                Bj = baby[j]
                acc = (acc * ((Q_cur[0] * Bj[1] - Bj[0] * Q_cur[1]) % m)) % m
                if (p_idx & 63) == 0:
                    g = math.gcd(acc, m)
                    if 1 < g < m:
                        return g, {"curves": curves_tried, "curve_muls": curve_muls, "stage": 2, "b1": b1, "b2": b2}, False
                    if g == m:
                        break
            g = math.gcd(acc, m)
            if 1 < g < m:
                return g, {"curves": curves_tried, "curve_muls": curve_muls, "stage": 2, "b1": b1, "b2": b2}, False

    return None, {"curves": curves_tried, "curve_muls": curve_muls}, False


def ecm_titans_factor(n: int, timeout_s: float = 30.0) -> FactorResult:
    """Bit-adaptive Montgomery ECM factoring baseline."""
    return factor_complete(n, _split_ecm_adaptive, timeout_s=timeout_s, algorithm="ecm_titans_factor")


# ---------------------------------------------------------------------------
# Section 3: Universal Empirical Scaling Falsifier & Titans Suite
# ---------------------------------------------------------------------------


def _ols_line(xs: list[float], ys: list[float]) -> tuple[float, float, float, float, float]:
    """Fit y = c0 + c1 * x by ordinary least squares; return (c0, c1, rmse, r2, aicc)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    c1 = (sxy / sxx) if sxx > 1e-18 else 0.0
    c0 = my - c1 * mx
    sse = sum((y - (c0 + c1 * x)) ** 2 for x, y in zip(xs, ys))
    mse = max(1e-18, sse / n)
    rmse = math.sqrt(mse)
    r2 = 1.0 - (sse / syy) if syy > 1e-18 else 1.0
    k = 2
    if n > k + 1:
        aicc = n * math.log(mse) + 2 * k + (2 * k * (k + 1)) / (n - k - 1)
    else:
        aicc = n * math.log(mse) + 2 * k
    return c0, c1, rmse, r2, aicc


def _complexity_features(bits: float) -> dict[str, float]:
    """Return regression features in log-work space for RSA bit-length `bits`."""
    ln2 = math.log(2.0)
    ln_n = max(2.0, float(bits) * ln2)
    ln_ln_n = max(0.5, math.log(ln_n))
    return {
        "poly": math.log(max(2.0, float(bits))),
        "l13": (ln_n ** (1.0 / 3.0)) * (ln_ln_n ** (2.0 / 3.0)),
        "l12": math.sqrt(ln_n * ln_ln_n),
        "exp": ln_n,
    }


def falsify_scaling_claim(
    bits_list: list[int] | tuple[int, ...],
    median_work: list[float] | tuple[float, ...],
    solve_rates: list[float] | tuple[float, ...] | None = None,
    name: str = "",
    work_unit: str = "ms",
) -> dict[str, Any]:
    """Statistically test whether empirical cost vs bit-length looks polynomial or super-polynomial."""
    rungs: list[tuple[int, float]] = []
    for idx, (b, w) in enumerate(zip(bits_list, median_work)):
        sr = solve_rates[idx] if solve_rates is not None else 1.0
        if sr >= 0.8 and w is not None and w > 0.0:
            rungs.append((int(b), float(w)))

    if len(rungs) < 4:
        return {
            "name": name,
            "n_rungs": len(rungs),
            "verdict": "INSUFFICIENT_RUNGS",
            "best_model": None,
            "local_degrees": [],
        }

    b_vals = [float(b) for b, _ in rungs]
    y_vals = [math.log(w) for _, w in rungs]
    feats_list = [_complexity_features(b) for b in b_vals]

    models: dict[str, dict[str, float]] = {}
    for mname in ("poly", "l13", "l12", "exp"):
        xs = [f[mname] for f in feats_list]
        c0, c1, rmse, r2, aicc = _ols_line(xs, y_vals)
        models[mname] = {"c0": c0, "c1": c1, "rmse": rmse, "r2": r2, "aicc": aicc}

    # Consecutive finite-difference effective polynomial degree d(log W)/d(log b)
    local_degs: list[dict[str, float]] = []
    for i in range(len(rungs) - 1):
        b0, w0 = rungs[i]
        b1, w1 = rungs[i + 1]
        deg = math.log(w1 / w0) / math.log(b1 / b0) if w1 > 0 and w0 > 0 and b1 > b0 else 0.0
        local_degs.append({"from_bits": b0, "to_bits": b1, "local_degree": round(deg, 3)})

    deg_start = local_degs[0]["local_degree"]
    deg_end = local_degs[-1]["local_degree"]

    # Robust half-slope test + out-of-sample polynomial blow-up test
    half_k = max(2, len(rungs) // 2)
    low_xs = [feats_list[i]["poly"] for i in range(half_k)]
    low_ys = [y_vals[i] for i in range(half_k)]
    high_xs = [feats_list[i]["poly"] for i in range(half_k - 1, len(rungs))]
    high_ys = [y_vals[i] for i in range(half_k - 1, len(rungs))]
    p0, p1, _, _, _ = _ols_line(low_xs, low_ys)
    _, high_slope, _, _, _ = _ols_line(high_xs, high_ys)
    local_deg_low_half = p1
    local_deg_high_half = high_slope
    deg_accel = local_deg_high_half - local_deg_low_half

    pred_top_log = p0 + p1 * feats_list[-1]["poly"]
    log_blowup = y_vals[-1] - pred_top_log
    poly_blowup_ratio = math.exp(min(100.0, max(-100.0, log_blowup)))

    pos_models = {k: v for k, v in models.items() if v["c1"] > 0.0}
    if not pos_models:
        pos_models = models
    best_model = min(pos_models, key=lambda k: pos_models[k]["rmse"])
    poly_rmse = models["poly"]["rmse"]
    best_nonpoly_name = min(("l13", "l12", "exp"), key=lambda k: models[k]["rmse"])
    best_nonpoly_rmse = models[best_nonpoly_name]["rmse"]

    # Rigorous verdict: require lowest RMSE (or within 5%), bounded upper-half degree (no upward cliff), and < 3x OOS blowup
    is_poly_rmse_ok = models["poly"]["c1"] > 0 and poly_rmse <= best_nonpoly_rmse * 1.05
    is_deg_stable = local_deg_high_half <= max(6.0, 1.35 * max(0.5, local_deg_low_half))
    is_oos_ok = poly_blowup_ratio < 3.0

    if is_poly_rmse_ok and is_deg_stable and is_oos_ok:
        verdict = "CONSISTENT_WITH_POLYNOMIAL"
        proj_model = "poly"
    else:
        proj_model = best_nonpoly_name if best_model == "poly" else best_model
        tag_map = {
            "exp": "FALSIFIED_EXPONENTIAL",
            "l12": "FALSIFIED_SUBEXP_L12",
            "l13": "FALSIFIED_SUBEXP_L13",
        }
        verdict = tag_map.get(proj_model, "FALSIFIED_SUPERPOLYNOMIAL")

    # Project winning model to 2048-bit RSA
    f2048 = _complexity_features(2048)
    pm = models[proj_model]
    ln_w_2048 = pm["c0"] + pm["c1"] * f2048[proj_model]
    log10_w_2048 = ln_w_2048 / math.log(10.0)
    if work_unit == "ms":
        log10_years_2048 = log10_w_2048 - math.log10(1000.0 * 86400.0 * 365.25)
    else:
        # Rough conversion assuming ~10^8 ops/sec single-core baseline for operation counts
        log10_years_2048 = log10_w_2048 - math.log10(1e8 * 86400.0 * 365.25)

    return {
        "name": name,
        "work_unit": work_unit,
        "n_rungs": len(rungs),
        "bits": [b for b, _ in rungs],
        "median_work": [round(w, 4) for _, w in rungs],
        "verdict": verdict,
        "best_model": best_model,
        "projection_model": proj_model,
        "models": {
            k: {m: round(val, 5) for m, val in v.items()}
            for k, v in models.items()
        },
        "local_degrees": local_degs,
        "local_deg_start": round(deg_start, 3),
        "local_deg_end": round(deg_end, 3),
        "local_deg_low_half": round(local_deg_low_half, 3),
        "local_deg_high_half": round(local_deg_high_half, 3),
        "degree_acceleration": round(deg_accel, 3),
        "poly_blowup_ratio": round(poly_blowup_ratio, 3),
        "log10_years_2048": round(log10_years_2048, 2),
    }


def calibrate_falsifier_polynomial_control(
    bits_list: tuple[int, ...] = (256, 384, 512, 768, 1024, 1536, 2048),
    n_seeds: int = 5,
    n_reps: int = 80,
    seed_base: int = 9050,
) -> dict[str, Any]:
    """Positive control: measure real modular exponentiation pow(3, n-1, n) across 256b..2048b."""
    rows: list[dict[str, Any]] = []
    med_ms_list: list[float] = []
    # Warm-up
    _ = pow(3, (1 << 1024) + 12345, (1 << 1024) + 12347)

    for bits in bits_list:
        rng = random.Random(seed_base + bits)
        moduli = [(rng.getrandbits(bits) | (1 << (bits - 1)) | 1) for _ in range(n_seeds)]
        samples_ms: list[float] = []
        for m in moduli:
            t0 = time.perf_counter()
            acc = 0
            e = m - 1
            for j in range(n_reps):
                acc ^= pow(3 + j, e, m)
            ms = (time.perf_counter() - t0) * 1000.0
            samples_ms.append(max(1e-4, ms + 0.0 * (acc & 1)))
        med = statistics.median(samples_ms)
        med_ms_list.append(med)
        rows.append({"bits": bits, "median_ms": round(med, 4), "min_ms": round(min(samples_ms), 4), "max_ms": round(max(samples_ms), 4)})

    analysis = falsify_scaling_claim(bits_list, med_ms_list, name="ModExp Polynomial Control", work_unit="ms")
    return {
        "n_seeds": n_seeds,
        "n_reps": n_reps,
        "rows": rows,
        "falsifier": analysis,
    }


def run_titans_scaling_suite(
    n_seeds: int = 5,
    seed_base: int = 9001,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Benchmark all 5 Classical Titans across balanced RSA ladders + Unbalanced Contrast."""
    n_stoch_seeds = max(9, n_seeds)
    rung_bits = (32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120)
    keys_by_bits: dict[int, list[dict[str, int]]] = {}
    for bits in rung_bits:
        cases = []
        for s_off in range(n_stoch_seeds):
            seed = seed_base + bits * 100 + s_off
            rng = random.Random(seed)
            n, p, q = generate_balanced_semiprime(bits, rng)
            cases.append({"seed": seed, "n": n, "p": p, "q": q})
        keys_by_bits[bits] = cases

    titans_spec: list[tuple[str, str, Any, tuple[int, ...], int]] = [
        ("pollard_rho_brent", "Pollard Rho (Brent)", pollard_rho_brent, (32, 40, 48, 56, 64, 72), n_stoch_seeds),
        ("squfof", "SQUFOF (Forms)", squfof, (32, 40, 48, 56, 64, 72), n_stoch_seeds),
        ("class_group_factor", "Class Group Cl(-kN)", class_group_factor, (32, 40, 48, 56, 64, 72, 80), n_stoch_seeds),
        ("ecm_titans_factor", "Adaptive ECM (X:Z)", ecm_titans_factor, (32, 40, 48, 56, 64, 72, 80, 88, 96, 104), n_stoch_seeds),
        ("apex_siqs_native", "APEX-SIQS (C99 Sieve)", apex_siqs_native, (56, 64, 72, 80, 88, 96, 104, 112, 120), n_seeds),
    ]

    titan_results: dict[str, Any] = {}
    for key, label, fn, bits_ladder, k_count in titans_spec:
        # Untimed warmup call (eliminates first-rung JIT / sieve-table allocation skew)
        _ = fn(keys_by_bits[bits_ladder[0]][0]["n"], timeout_s=min(4.0, timeout_s))

        ladder_rows: list[dict[str, Any]] = []
        med_ms_vals: list[float] = []
        sr_vals: list[float] = []
        work_bits: list[int] = []

        for bits in bits_ladder:
            times_ms: list[float] = []
            solved_cnt = 0
            verified_cnt = 0
            for c in keys_by_bits[bits][:k_count]:
                res = fn(c["n"], timeout_s=timeout_s)
                if res.solved and res.factors is not None:
                    solved_cnt += 1
                    if verify_factorization(c["n"], res.factors):
                        verified_cnt += 1
                    times_ms.append(max(0.01, res.elapsed_s * 1000.0))
                else:
                    times_ms.append(res.elapsed_s * 1000.0)
            sr = solved_cnt / k_count
            med_ms = statistics.median(times_ms)
            ladder_rows.append({
                "bits": bits,
                "n_seeds": k_count,
                "solved": solved_cnt,
                "verified": verified_cnt,
                "solve_rate": sr,
                "median_ms": round(med_ms, 3),
                "min_ms": round(min(times_ms), 3),
                "max_ms": round(max(times_ms), 3),
            })
            work_bits.append(bits)
            med_ms_vals.append(med_ms)
            sr_vals.append(sr)

        fals = falsify_scaling_claim(work_bits, med_ms_vals, solve_rates=sr_vals, name=label, work_unit="ms")
        titan_results[key] = {
            "label": label,
            "ladder": ladder_rows,
            "falsifier": fals,
        }

    # Unbalanced 112-bit contrast: 28-bit factor inside 112-bit N
    unbal_cases: list[dict[str, int]] = []
    for i in range(n_seeds):
        rng = random.Random(seed_base + 500 + i)
        while True:
            p = random_prime(28, rng)
            q = random_prime(84, rng)
            n = p * q
            if p != q and n.bit_length() == 112:
                unbal_cases.append({"seed": seed_base + 500 + i, "n": n, "p": p, "q": q})
                break

    unbalanced_contrast: dict[str, Any] = {}
    for key, fn, to_s in (
        ("ecm_titans_factor", ecm_titans_factor, 10.0),
        ("class_group_factor", class_group_factor, 3.0),
        ("apex_siqs_native", apex_siqs_native, 10.0),
    ):
        ts: list[float] = []
        solved_c = 0
        for c in unbal_cases:
            res = fn(c["n"], timeout_s=to_s)
            if res.solved and verify_factorization(c["n"], res.factors):
                solved_c += 1
            ts.append(res.elapsed_s * 1000.0)
        unbalanced_contrast[key] = {
            "solved": solved_c,
            "n_seeds": n_seeds,
            "median_ms": round(statistics.median(ts), 2),
        }

    control = calibrate_falsifier_polynomial_control()
    return {
        "n_seeds": n_seeds,
        "titans": titan_results,
        "polynomial_control": control,
        "unbalanced_28b_in_112b": unbalanced_contrast,
    }


# ---------------------------------------------------------------------------
# Section 4: Dickman Smoothness Wall & GNFS Polynomial Selection Lab
# ---------------------------------------------------------------------------


def _build_dickman_table() -> np.ndarray:
    """Tabulate Dickman's rho(u) on [0, 12] via Euler-trapezoid integration of u*rho'(u) = -rho(u-1)."""
    global _DICKMAN_TABLE
    if _DICKMAN_TABLE is not None:
        return _DICKMAN_TABLE
    h = _DICKMAN_STEP
    k_step = int(round(1.0 / h))
    n_pts = int(round(_DICKMAN_MAX_U / h)) + 1
    rho = np.zeros(n_pts, dtype=np.float64)
    for i in range(k_step + 1):
        rho[i] = 1.0
    for i in range(k_step + 1, min(2 * k_step + 1, n_pts)):
        u = i * h
        rho[i] = 1.0 - math.log(u)
    for i in range(2 * k_step + 1, n_pts):
        u_prev = (i - 1) * h
        u_cur = i * h
        # Predictor-corrector (Heun's method) for high accuracy
        d_prev = -rho[i - 1 - k_step] / u_prev
        pred = rho[i - 1] + h * d_prev
        d_cur = -rho[i - k_step] / u_cur
        rho[i] = max(0.0, rho[i - 1] + 0.5 * h * (d_prev + d_cur))
        _ = pred
    _DICKMAN_TABLE = rho
    return rho


def dickman_rho(u: float) -> float:
    """Evaluate Dickman-de Bruijn smoothness probability rho(u)."""
    if u <= 1.0:
        return 1.0
    if u <= 2.0:
        return 1.0 - math.log(u)
    tbl = _build_dickman_table()
    if u < _DICKMAN_MAX_U:
        pos = u / _DICKMAN_STEP
        idx = int(pos)
        frac = pos - idx
        if idx + 1 < len(tbl):
            return float(tbl[idx] * (1.0 - frac) + tbl[idx + 1] * frac)
        return float(tbl[-1])
    # De Bruijn saddle-point approximation for large u
    lu = math.log(u)
    return math.exp(-u * (lu + math.log(lu) - 1.0))


def _trim_poly(coeffs: list[int]) -> list[int]:
    """Strip trailing high-degree zero coefficients."""
    c = list(coeffs)
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return c


def eval_poly(coeffs: list[int], x: int) -> int:
    """Evaluate univariate polynomial sum c_i * x^i via Horner's method."""
    acc = 0
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def eval_homog_poly(coeffs: list[int], a: int, b: int) -> int:
    """Evaluate homogeneous bivariate form sum_{i=0}^d c_i * a^i * b^(d-i)."""
    d = len(coeffs) - 1
    acc = 0
    b_pow = 1
    for i in range(d, -1, -1):
        # Better: iterative Horner in a and powers of b
        _ = i
        break
    res = coeffs[0] * pow(b, d) if d >= 0 else 0
    a_pow = 1
    for i in range(1, d + 1):
        a_pow *= a
        b_pow = pow(b, d - i)
        res += coeffs[i] * a_pow * b_pow
    return res


def exact_poly_resultant(f_in: list[int], g_in: list[int]) -> int:
    """Compute exact integer Sylvester resultant Res(f, g) via Bareiss elimination."""
    f = _trim_poly(f_in)
    g = _trim_poly(g_in)
    m = len(f) - 1
    n = len(g) - 1
    if m == 0 and n == 0:
        return 1
    if m == 0:
        return pow(f[0], n)
    if n == 0:
        return pow(g[0], m)

    size = m + n
    f_rev = list(reversed(f))
    g_rev = list(reversed(g))
    M: list[list[int]] = [[0] * size for _ in range(size)]
    for i in range(n):
        for j, coeff in enumerate(f_rev):
            M[i][i + j] = coeff
    for i in range(m):
        for j, coeff in enumerate(g_rev):
            M[n + i][i + j] = coeff

    # Exact Bareiss determinant
    sign = 1
    prev = 1
    for k in range(size - 1):
        if M[k][k] == 0:
            swap_r = -1
            for r in range(k + 1, size):
                if M[r][k] != 0:
                    swap_r = r
                    break
            if swap_r < 0:
                return 0
            M[k], M[swap_r] = M[swap_r], M[k]
            sign = -sign
        piv = M[k][k]
        for i in range(k + 1, size):
            mik = M[i][k]
            for j in range(k + 1, size):
                M[i][j] = (M[i][j] * piv - mik * M[k][j]) // prev
        prev = piv
    return sign * M[-1][-1]


def _poly_gcd_mod(a: list[int], b: list[int], p: int) -> list[int]:
    """Compute monic polynomial gcd in F_p[x] (low-to-high representation)."""
    def trim(u: list[int]) -> list[int]:
        u = [c % p for c in u]
        while u and u[-1] == 0:
            u.pop()
        return u

    a, b = trim(a), trim(b)
    while b:
        deg_b = len(b) - 1
        inv_lc = pow(b[-1], -1, p)
        rem = a[:]
        while len(rem) - 1 >= deg_b:
            shift = (len(rem) - 1) - deg_b
            fac = (rem[-1] * inv_lc) % p
            for i in range(deg_b + 1):
                rem[i + shift] = (rem[i + shift] - fac * b[i]) % p
            while rem and rem[-1] == 0:
                rem.pop()
        a, b = b, rem
    if not a:
        return []
    inv = pow(a[-1], -1, p)
    return [(c * inv) % p for c in a]


def _poly_mul_mod(a: list[int], b: list[int], mod_p: list[int], p: int) -> list[int]:
    """Multiply two polynomials modulo monic `mod_p` in F_p[x]."""
    out = [0] * (len(a) + len(b))
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] = (out[i + j] + ai * bj) % p
    while out and out[-1] == 0:
        out.pop()
    deg_m = len(mod_p) - 1
    while len(out) - 1 >= deg_m:
        shift = (len(out) - 1) - deg_m
        fac = out[-1] % p
        for i in range(deg_m + 1):
            out[i + shift] = (out[i + shift] - fac * mod_p[i]) % p
        while out and out[-1] == 0:
            out.pop()
    return out


def _poly_pow_mod(base: list[int], exp: int, mod_p: list[int], p: int) -> list[int]:
    """Compute base^exp mod (mod_p, p) in F_p[x]."""
    res = [1]
    cur = base[:]
    while exp > 0:
        if exp & 1:
            res = _poly_mul_mod(res, cur, mod_p, p)
        exp >>= 1
        if exp > 0:
            cur = _poly_mul_mod(cur, cur, mod_p, p)
    return res


def poly_roots_mod_prime(coeffs: list[int], p: int) -> list[int]:
    """Return sorted distinct roots of sum c_i x^i ≡ 0 (mod p) for prime p."""
    c_mod = [c % p for c in coeffs]
    while len(c_mod) > 1 and c_mod[-1] == 0:
        c_mod.pop()
    deg = len(c_mod) - 1
    if deg <= 0:
        return []
    if deg == 1:
        return [((-c_mod[0]) * pow(c_mod[1], -1, p)) % p]
    if p <= 23:
        roots = []
        for x in range(p):
            acc = 0
            for c in reversed(c_mod):
                acc = (acc * x + c) % p
            if acc == 0:
                roots.append(x)
        return roots
    if deg == 2:
        a2, a1, a0 = c_mod[2], c_mod[1], c_mod[0]
        disc = (a1 * a1 - 4 * a2 * a0) % p
        if disc == 0:
            return [((-a1) * pow((2 * a2) % p, -1, p)) % p]
        if legendre_symbol(disc, p) != 1:
            return []
        sq = tonelli_shanks(disc, p)
        inv2a = pow((2 * a2) % p, -1, p)
        r1 = ((-a1 + sq) * inv2a) % p
        r2 = ((-a1 - sq) * inv2a) % p
        return sorted((r1, r2))

    # Cantor-Zassenhaus equal-degree factorization for deg >= 3
    roots: list[int] = []
    if c_mod[0] == 0:
        roots.append(0)
        while c_mod and c_mod[0] == 0:
            c_mod.pop(0)
    if len(c_mod) <= 1:
        return roots
    inv_lc = pow(c_mod[-1], -1, p)
    f_monic = [(c * inv_lc) % p for c in c_mod]

    # gcd(f, x^p - x) yields squarefree product of all linear factors
    xp = _poly_pow_mod([0, 1], p, f_monic, p)
    xp_minus_x = xp[:] + [0] * max(0, 2 - len(xp))
    xp_minus_x[1] = (xp_minus_x[1] - 1) % p
    g = _poly_gcd_mod(f_monic, xp_minus_x, p)
    if len(g) <= 1:
        return sorted(roots)

    rng = random.Random(p ^ 0x5A5A)
    stack = [g]
    while stack:
        cur = stack.pop()
        d = len(cur) - 1
        if d <= 0:
            continue
        if d == 1:
            roots.append((-cur[0] * pow(cur[1], -1, p)) % p)
            continue
        for _ in range(40):
            a_shift = rng.randrange(p)
            h = _poly_pow_mod([a_shift, 1], (p - 1) >> 1, cur, p)
            if not h:
                h = [p - 1]
            else:
                h[0] = (h[0] - 1) % p
            split = _poly_gcd_mod(cur, h, p)
            if 1 <= len(split) - 1 < d:
                # Divide cur by split via long division mod p
                quo = [0] * (d - (len(split) - 1) + 1)
                rem = cur[:]
                sd = len(split) - 1
                inv_s = pow(split[-1], -1, p)
                for k_pos in range(d - sd, -1, -1):
                    if len(rem) - 1 < k_pos + sd:
                        continue
                    cf = (rem[k_pos + sd] * inv_s) % p
                    quo[k_pos] = cf
                    for j in range(sd + 1):
                        rem[k_pos + j] = (rem[k_pos + j] - cf * split[j]) % p
                    while rem and rem[-1] == 0:
                        rem.pop()
                stack.append(split)
                stack.append(quo)
                break
    return sorted(set(roots))


def compute_murphy_alpha(coeffs: list[int], b_alpha: int = 150) -> float:
    """Compute Murphy's alpha(F) = sum_{p <= B} (1/(p-1) - cont_p(F)) * ln(p).

    Negative alpha means F has MORE small prime roots than a random integer
    (effective smaller algebraic side); positive alpha means fewer roots.
    """
    c = _trim_poly(coeffs)
    d = len(c) - 1
    if d <= 0:
        return 0.0
    deriv = [i * c[i] for i in range(1, d + 1)]
    alpha = 0.0
    for p in _get_primes(b_alpha):
        cont = 0.0
        for r in poly_roots_mod_prime(c, p):
            df_val = eval_poly(deriv, r) % p
            if df_val != 0:
                cont += p / (p * p - 1.0)
            else:
                # Ramified root mod p: check lift mod p^2 for refined contribution
                f_r = eval_poly(c, r)
                if f_r % (p * p) == 0:
                    cont += 1.0 / (p - 1.0)
                else:
                    cont += 1.0 / (p * (p + 1.0))
        if c[-1] % p == 0:
            # Projective root at infinity (p | b)
            cont += p / (p * p - 1.0)
        # Projective normalization divides by (p + 1)/p ~ cont already normalized per coprime pair
        alpha += (1.0 / (p - 1.0) - cont * (p / (p + 1.0))) * math.log(p)
    return alpha


def compute_skewed_log_norm(coeffs: list[int], skew: float) -> float:
    """Compute mean natural log |F(x, y)| over ellipse (s*cos t, sin t), scaled by s^(-deg/2)."""
    c = _trim_poly(coeffs)
    d = len(c) - 1
    if d <= 0 or skew <= 0.0:
        return 0.0
    # Use log-scale normalized coefficients to remain immune to arbitrarily huge RSA N
    max_abs = max((abs(ci) for ci in c), default=1)
    log_scale = math.log(max(1, max_abs))
    s_inv_scale = math.exp(-0.5 * d * math.log(skew))
    # Rescale coefficients relative to max_abs so float quadrature never overflows even at 4096b
    scaled = [ci / float(max_abs) if max_abs < (1 << 900) else float(ci >> (max_abs.bit_length() - 400)) for ci in c]
    if max_abs >= (1 << 900):
        log_scale = math.log(max(abs(x) for x in scaled)) + (max_abs.bit_length() - 400) * math.log(2.0)
        m2 = max(abs(x) for x in scaled)
        scaled = [x / m2 for x in scaled]
        log_scale = math.log(m2) + (max_abs.bit_length() - 400) * math.log(2.0)

    n_theta = 16
    tot = 0.0
    for k in range(n_theta):
        theta = (k + 0.5) * math.pi / n_theta
        x = math.sqrt(skew) * math.cos(theta)
        y = (1.0 / math.sqrt(skew)) * math.sin(theta)
        val = 0.0
        for i, ci in enumerate(scaled):
            if ci != 0.0:
                val += ci * (x ** i) * (y ** (d - i))
        tot += math.log(max(1e-30, abs(val)))
    _ = s_inv_scale
    return log_scale + tot / n_theta


def optimize_skewness(coeffs: list[int]) -> tuple[float, float]:
    """Find skewness s minimizing skewed log-norm(F, s) via golden-section search."""
    c = _trim_poly(coeffs)
    d = len(c) - 1
    if d <= 0:
        return 1.0, 0.0
    # Upper log(s) bound from ratio |c_0 / c_d|^(1/d)
    c0 = max(1, abs(c[0]))
    cd = max(1, abs(c[-1]))
    s_hi_log = max(3.5, (math.log(c0) - math.log(cd)) / max(1, d) + 2.5)
    lo, hi = -2.0, min(40.0, s_hi_log)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    f1 = compute_skewed_log_norm(c, math.exp(x1))
    f2 = compute_skewed_log_norm(c, math.exp(x2))
    for _ in range(28):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = compute_skewed_log_norm(c, math.exp(x1))
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = compute_skewed_log_norm(c, math.exp(x2))
    best_log = 0.5 * (lo + hi)
    best_s = math.exp(best_log)
    return best_s, compute_skewed_log_norm(c, best_s)


def _balanced_base_m_coeffs(n: int, m: int, degree: int, target_ad: int | None = None) -> list[int]:
    """Expand n (or n - target_ad * m^degree) in signed balanced base-m digits."""
    if target_ad is not None:
        rem = n - target_ad * pow(m, degree)
        coeffs = []
        half_m = m // 2
        for _ in range(degree):
            d_i = rem % m
            if d_i > half_m:
                d_i -= m
            coeffs.append(d_i)
            rem = (rem - d_i) // m
        coeffs.append(target_ad + rem)
        return coeffs

    rem = n
    coeffs = []
    half_m = m // 2
    for _ in range(degree):
        d_i = rem % m
        if d_i > half_m:
            d_i -= m
        coeffs.append(d_i)
        rem = (rem - d_i) // m
    coeffs.append(rem)
    return coeffs


def gnfs_base_m_poly(n: int, degree: int = 3, b_alpha: int = 150) -> dict[str, Any]:
    """Standard Base-m GNFS polynomial pair (G = x - m, F = sum c_i x^i with F(m) == N)."""
    m = _integer_kth_root(n, degree)
    f = _balanced_base_m_coeffs(n, m, degree)
    g = [-m, 1]
    skew, lnorm = optimize_skewness(f)
    alpha = compute_murphy_alpha(f, b_alpha=b_alpha)
    return {
        "method": "base_m",
        "degree_g": 1,
        "degree_f": len(_trim_poly(f)) - 1,
        "m": m,
        "g": g,
        "f": f,
        "skew": skew,
        "log_norm_f": lnorm,
        "log_norm_g": compute_skewed_log_norm(g, skew),
        "alpha": alpha,
        "score": lnorm + compute_skewed_log_norm(g, skew) + alpha,
    }


def gnfs_kleinjung_rotated_poly(
    n: int,
    degree: int = 3,
    ad_pool: tuple[int, ...] = (1, 2, 6, 12, 24, 30, 60, 120, 210, 420, 840, 1260, 2520),
    rot_u_range: int = 4,
    rot_v_range: int = 8,
    b_alpha: int = 150,
) -> dict[str, Any]:
    """Kleinjung-style smooth leading-coeff + linear/quadratic rotation search (F(m) == N exact)."""
    cands: list[dict[str, Any]] = []
    for ad in ad_pool:
        if pow(ad, degree + 2) >= n:
            continue
        m_est = _integer_kth_root(n // ad, degree)
        # Refine m to minimize |n - ad * m^degree|
        best_m = m_est
        best_err = abs(n - ad * pow(m_est, degree))
        for dm in (-1, 1, 2):
            mc = m_est + dm
            if mc >= 4:
                err = abs(n - ad * pow(mc, degree))
                if err < best_err:
                    best_m, best_err = mc, err
        if ad * (degree + 1) >= max(8, best_m // 2):
            continue
        f = _balanced_base_m_coeffs(n, best_m, degree, target_ad=ad)
        g = [-best_m, 1]
        skew, lf = optimize_skewness(f)
        lg = compute_skewed_log_norm(g, skew)
        al = compute_murphy_alpha(f, b_alpha=b_alpha)
        cands.append({
            "m": best_m,
            "f": f,
            "g": g,
            "skew": skew,
            "log_norm_f": lf,
            "log_norm_g": lg,
            "alpha": al,
            "score": lf + lg + al,
        })

    if not cands:
        return gnfs_base_m_poly(n, degree=degree, b_alpha=b_alpha)

    cands.sort(key=lambda r: r["score"])
    best_poly = cands[0]
    best_score = best_poly["score"]

    # Rotate top-3 candidates: F_rot(x) = F(x) + (u*x + v)*(x - m) leaves F_rot(m) == N invariant
    for base in cands[:3]:
        m = base["m"]
        f0 = base["f"]
        skew0 = base["skew"]
        for u in range(-rot_u_range, rot_u_range + 1):
            for v in range(-rot_v_range, rot_v_range + 1):
                if u == 0 and v == 0:
                    continue
                f_rot = f0[:]
                while len(f_rot) < 3:
                    f_rot.append(0)
                f_rot[0] -= v * m
                f_rot[1] += v - u * m
                f_rot[2] += u
                skew_r, lf_r = optimize_skewness(f_rot) if abs(u) > 0 else (skew0, compute_skewed_log_norm(f_rot, skew0))
                lg_r = compute_skewed_log_norm(base["g"], skew_r)
                # Fast pre-screen on norm before Murphy alpha
                if lf_r + lg_r > best_score + 4.5:
                    continue
                al_r = compute_murphy_alpha(f_rot, b_alpha=b_alpha)
                sc_r = lf_r + lg_r + al_r
                if sc_r < best_score:
                    best_score = sc_r
                    best_poly = {
                        "m": m,
                        "f": f_rot,
                        "g": base["g"],
                        "skew": skew_r,
                        "log_norm_f": lf_r,
                        "log_norm_g": lg_r,
                        "alpha": al_r,
                        "score": sc_r,
                    }

    return {
        "method": "kleinjung_rot",
        "degree_g": 1,
        "degree_f": len(_trim_poly(best_poly["f"])) - 1,
        **best_poly,
    }


def _make_primitive(coeffs: list[int]) -> list[int]:
    """Strip content gcd and normalize sign of leading coefficient."""
    c = _trim_poly(coeffs)
    g = 0
    for v in c:
        g = math.gcd(g, abs(v))
    if g > 1:
        c = [v // g for v in c]
    if c and c[-1] < 0:
        c = [-v for v in c]
    return c


def gnfs_lll_nonlinear_pair(
    n: int,
    degree: int = 2,
    n_trials: int = 12,
    seed: int = 0,
    b_alpha: int = 150,
) -> dict[str, Any]:
    """Construct balanced (d, d) non-linear GNFS polynomial pairs via C99 GMP-LLL."""
    rng = random.Random(seed ^ (n & 0xFFFFFFFF))
    dim = degree + 1
    prec_bits = max(256, n.bit_length() + 96)
    best: dict[str, Any] | None = None
    best_score = 1e18

    lo_m = max(3, n // 6)
    hi_m = max(lo_m + 10, (5 * n) // 6)

    for _ in range(n_trials):
        m = rng.randrange(lo_m, hi_m)
        if math.gcd(m, n) != 1:
            continue
        basis: list[list[int]] = [[n] + [0] * degree]
        m_pow = 1
        for j in range(1, dim):
            m_pow = (m_pow * m) % n
            row = [0] * dim
            row[0] = -m_pow
            row[j] = 1
            basis.append(row)

        red = _lll_exact(basis, prec_bits=prec_bits)
        polys = [_make_primitive(row) for row in red]
        full_deg = [p for p in polys if len(p) - 1 == degree]
        if len(full_deg) < 2:
            full_deg = [p for p in polys if len(p) - 1 >= max(1, degree - 1)]
        for i in range(len(full_deg)):
            for j in range(i + 1, len(full_deg)):
                f1, f2 = full_deg[i], full_deg[j]
                if f1 == f2:
                    continue
                res = exact_poly_resultant(f1, f2)
                if res == 0 or (res % n) != 0:
                    continue
                if (eval_poly(f1, m) % n) != 0 or (eval_poly(f2, m) % n) != 0:
                    continue
                lf1 = compute_skewed_log_norm(f1, 1.0)
                lf2 = compute_skewed_log_norm(f2, 1.0)
                al1 = compute_murphy_alpha(f1, b_alpha=b_alpha)
                al2 = compute_murphy_alpha(f2, b_alpha=b_alpha)
                sc = lf1 + lf2 + al1 + al2
                if sc < best_score:
                    best_score = sc
                    best = {
                        "method": f"lll_deg_{degree}_{degree}",
                        "degree_g": len(f1) - 1,
                        "degree_f": len(f2) - 1,
                        "m": m,
                        "g": f1,
                        "f": f2,
                        "skew": 1.0,
                        "log_norm_g": lf1,
                        "log_norm_f": lf2,
                        "alpha_g": al1,
                        "alpha_f": al2,
                        "alpha": al1 + al2,
                        "resultant": res,
                        "score": sc,
                    }

    if best is None:
        raise RuntimeError(f"Failed to construct LLL degree-{degree} poly pair for {n.bit_length()}b N")
    return best


# ---------------------------------------------------------------------------
# Fast 2D Line Sieve Smoothness Verifier
# ---------------------------------------------------------------------------


def _build_poly_sieve_table(
    coeffs: list[int],
    b_smooth: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute (p_arr, roots_arr, lp_arr, proj_primes_lp) for fast 2D line sieving."""
    c = _trim_poly(coeffs)
    primes = _get_primes(b_smooth)
    ps: list[int] = []
    rs: list[int] = []
    lps: list[int] = []
    proj_pairs: list[tuple[int, int]] = []
    log_scale = 8.0

    for p in primes:
        lp = max(1, int(round(math.log2(p) * log_scale)))
        for r in poly_roots_mod_prime(c, p):
            ps.append(p)
            rs.append(r)
            lps.append(lp)
        if c[-1] % p == 0:
            proj_pairs.append((p, lp))

    return (
        np.array(ps, dtype=np.int64),
        np.array(rs, dtype=np.int64),
        np.array(lps, dtype=np.uint16),
        np.array(proj_pairs, dtype=np.int64) if proj_pairs else np.zeros((0, 2), dtype=np.int64),
    )


def _is_b_smooth(val: int, primes: list[int]) -> bool:
    """Return True iff |val| > 0 factors completely over `primes`."""
    rem = -val if val < 0 else val
    if rem == 0:
        return False
    if rem == 1:
        return True
    tz = (rem & -rem).bit_length() - 1
    if tz:
        rem >>= tz
    if rem == 1:
        return True
    b_max = primes[-1]
    for p in primes[1:]:
        if p * p > rem:
            return rem <= b_max
        if rem % p == 0:
            while rem % p == 0:
                rem //= p
            if rem == 1:
                return True
    return rem == 1


def sieve_poly_pair_smoothness(
    g_coeffs: list[int],
    f_coeffs: list[int],
    skew: float = 1.0,
    area_target: int = 60_000,
    b_smooth: int = 8_000,
    sample_smooth_inputs_only: bool = False,
) -> dict[str, Any]:
    """2D line-sieve coprime (a, b) pairs and verify smoothness of g(a, b) and f(a, b)."""
    s_box = max(0.05, min(64.0, float(skew)))
    b_max = max(3, min(400, int(round(math.sqrt(area_target / (2.0 * s_box))))))
    a_max = max(12, int(round(area_target / (2.0 * b_max))))
    width = 2 * a_max + 1

    primes = _get_primes(b_smooth)
    p1, r1, lp1, proj1 = _build_poly_sieve_table(g_coeffs, b_smooth)
    p2, r2, lp2, proj2 = _build_poly_sieve_table(f_coeffs, b_smooth)

    log_scale = 8
    fudge_bits = 2.6 * math.log2(b_smooth)
    sieve1 = np.empty(width, dtype=np.uint16)
    sieve2 = np.empty(width, dtype=np.uint16)
    a_grid = np.arange(-a_max, a_max + 1, dtype=np.int64)
    coprime_mask = np.empty(width, dtype=bool)
    smooth_small_primes = (2, 3, 5, 7, 11, 13)

    if sample_smooth_inputs_only:
        smooth_a = np.array([_is_b_smooth(abs(int(a)) if a != 0 else 1, list(smooth_small_primes)) for a in a_grid], dtype=bool)
    else:
        smooth_a = None

    coprime_tested = 0
    cand_surv = 0
    g_smooth_cnt = 0
    f_smooth_cnt = 0
    joint_smooth_cnt = 0
    log2_g_samples: list[float] = []
    log2_f_samples: list[float] = []

    deg1 = len(_trim_poly(g_coeffs)) - 1
    deg2 = len(_trim_poly(f_coeffs)) - 1

    def _row_thresh(coeffs: list[int], b_val: int) -> int:
        pts = (-a_max, -(a_max // 2), 0, a_max // 2, a_max)
        mx = max(abs(eval_homog_poly(coeffs, a, b_val)) for a in pts)
        bits_est = max(1.0, mx.bit_length() - fudge_bits)
        return max(0, int(bits_est * log_scale))

    def _sieve_row(sieve_buf: np.ndarray, p_arr: np.ndarray, r_arr: np.ndarray, lp_arr: np.ndarray, proj_arr: np.ndarray, b_val: int) -> None:
        sieve_buf.fill(0)
        if len(p_arr):
            starts = (b_val * r_arr + a_max) % p_arr
            # Separate small primes (multi-hit in row) from large primes (0 or 1 hit in row)
            large_mask = p_arr >= width
            hit_large = large_mask & (starts < width)
            if np.any(hit_large):
                np.add.at(sieve_buf, starts[hit_large], lp_arr[hit_large])
            small_idx = np.flatnonzero(~large_mask)
            for idx in small_idx.tolist():
                p = int(p_arr[idx])
                s0 = int(starts[idx])
                lp = int(lp_arr[idx])
                sieve_buf[s0::p] += lp
        for i in range(len(proj_arr)):
            p = int(proj_arr[i, 0])
            if (b_val % p) == 0:
                sieve_buf += int(proj_arr[i, 1])

    for b in range(1, b_max + 1):
        if sample_smooth_inputs_only and not _is_b_smooth(b, list(smooth_small_primes)):
            continue
        np.equal(np.gcd(np.abs(a_grid), b), 1, out=coprime_mask)
        if smooth_a is not None:
            coprime_mask &= smooth_a
        n_cop = int(np.count_nonzero(coprime_mask))
        if n_cop == 0:
            continue
        coprime_tested += n_cop

        # Midpoint norm samples for empirical Dickman comparison
        a_sample = min(a_max, max(1, b))
        vg = abs(eval_homog_poly(g_coeffs, a_sample, b))
        vf = abs(eval_homog_poly(f_coeffs, a_sample, b))
        log2_g_samples.append(max(1.0, float(vg.bit_length())))
        log2_f_samples.append(max(1.0, float(vf.bit_length())))

        t1 = _row_thresh(g_coeffs, b)
        t2 = _row_thresh(f_coeffs, b)
        _sieve_row(sieve1, p1, r1, lp1, proj1, b)
        _sieve_row(sieve2, p2, r2, lp2, proj2, b)

        m1 = coprime_mask & (sieve1 >= t1)
        m2 = coprime_mask & (sieve2 >= t2)
        both_m = m1 & m2
        cand_surv += int(np.count_nonzero(both_m))

        for off in np.flatnonzero(m1).tolist():
            a_val = int(a_grid[off])
            if _is_b_smooth(eval_homog_poly(g_coeffs, a_val, b), primes):
                g_smooth_cnt += 1
        for off in np.flatnonzero(m2).tolist():
            a_val = int(a_grid[off])
            if _is_b_smooth(eval_homog_poly(f_coeffs, a_val, b), primes):
                f_smooth_cnt += 1
        for off in np.flatnonzero(both_m).tolist():
            a_val = int(a_grid[off])
            vg_val = eval_homog_poly(g_coeffs, a_val, b)
            vf_val = eval_homog_poly(f_coeffs, a_val, b)
            if _is_b_smooth(vg_val, primes) and _is_b_smooth(vf_val, primes):
                joint_smooth_cnt += 1

    log2_B = math.log2(b_smooth)
    med_g_bits = statistics.median(log2_g_samples) if log2_g_samples else 1.0
    med_f_bits = statistics.median(log2_f_samples) if log2_f_samples else 1.0
    u1 = med_g_bits / log2_B
    u2 = med_f_bits / log2_B
    joint_rate = joint_smooth_cnt / max(1, coprime_tested)
    alg_rate = f_smooth_cnt / max(1, coprime_tested)
    _ = deg1, deg2
    return {
        "a_max": a_max,
        "b_max": b_max,
        "b_smooth": b_smooth,
        "coprime_tested": coprime_tested,
        "cand_survivors": cand_surv,
        "g_smooth": g_smooth_cnt,
        "f_smooth": f_smooth_cnt,
        "joint_smooth": joint_smooth_cnt,
        "g_smooth_rate": g_smooth_cnt / max(1, coprime_tested),
        "f_smooth_rate": alg_rate,
        "joint_smooth_rate": joint_rate,
        "pairs_per_joint_smooth": (coprime_tested / joint_smooth_cnt) if joint_smooth_cnt > 0 else None,
        "pairs_per_f_smooth": (coprime_tested / f_smooth_cnt) if f_smooth_cnt > 0 else None,
        "med_g_bits": round(med_g_bits, 2),
        "med_f_bits": round(med_f_bits, 2),
        "dickman_pred_joint_rate": dickman_rho(u1) * dickman_rho(u2),
    }


def run_dickman_and_siqs_wall(
    bits_list: tuple[int, ...] = (64, 80, 96, 112),
    n_seeds: int = 5,
    seed_base: int = 9101,
    b_smooth: int = 6_000,
    n_samples: int = 4_000,
) -> dict[str, Any]:
    """Compare empirical B-smoothness rates: random N-sized ints vs QS Q(x) vs KS-SIQS Q(x)."""
    primes = _get_primes(b_smooth)
    log2_B = math.log2(b_smooth)
    rows: list[dict[str, Any]] = []

    for bits in bits_list:
        rand_rates: list[float] = []
        qs_rates: list[float] = []
        siqs_rates: list[float] = []
        u_qs_list: list[float] = []

        for s_off in range(n_seeds):
            seed = seed_base + bits * 100 + s_off
            rng = random.Random(seed)
            n, _, _ = generate_balanced_semiprime(bits, rng)
            sqrt_n = math.isqrt(n) + 1

            # 1. Random numbers near N magnitude
            r_cnt = 0
            for _ in range(n_samples):
                val = rng.randrange(n // 2, n)
                if _is_b_smooth(val, primes):
                    r_cnt += 1
            rand_rates.append(r_cnt / n_samples)

            # 2. Naive QS values (floor(sqrt(N)) + x)^2 - N
            q_cnt = 0
            qs_bits_sum = 0.0
            for x in range(1, n_samples + 1):
                val = abs((sqrt_n + x) ** 2 - n)
                qs_bits_sum += val.bit_length()
                if _is_b_smooth(val, primes):
                    q_cnt += 1
            qs_rates.append(q_cnt / n_samples)
            u_qs_list.append((qs_bits_sum / n_samples) / log2_B)

            # 3. KS-multiplied SIQS residues (k*N)*x_a^2 - k*N style optimal multiplier mod small primes
            k_best, _ = choose_multiplier(n, max_k=83, prime_bound=120, pen=0.5, w2=1.0)
            kn = k_best * n
            # Simulate a typical SIQS polynomial value near M_sieve = sqrt(2*kn)/a where a ~ sqrt(2*kn)/2000 -> residual ~ sqrt(kn)*400
            sk_root = math.isqrt(kn) + 1
            s_cnt = 0
            for x in range(1, n_samples + 1):
                # Multiply small residues near sieve root sqrt(k*N)
                val = abs((sk_root + x) ** 2 - kn)
                if _is_b_smooth(val, primes):
                    s_cnt += 1
            siqs_rates.append(s_cnt / n_samples)

        med_u_qs = statistics.median(u_qs_list)
        rows.append({
            "bits": bits,
            "b_smooth": b_smooth,
            "random_n_smooth_rate": round(statistics.median(rand_rates), 7),
            "dickman_n_pred": round(dickman_rho(bits / log2_B), 7),
            "qs_poly_smooth_rate": round(statistics.median(qs_rates), 7),
            "ks_siqs_poly_smooth_rate": round(statistics.median(siqs_rates), 7),
            "dickman_qs_pred": round(dickman_rho(med_u_qs), 7),
            "ks_boost_ratio": round(
                statistics.median(siqs_rates) / max(1e-9, statistics.median(qs_rates)), 2
            ),
        })

    # Size-matched shell audit: compare coprime ALL vs 13-smooth (a,b) in [100,220] x [40,90]
    shell_primes = _get_primes(4_000)
    sm_input_primes = [2, 3, 5, 7, 11, 13]
    shell_rows: list[dict[str, Any]] = []
    for sh_bits in (64, 80):
        tot_all = hit_all = tot_sm = hit_sm = 0
        for s_off in range(n_seeds):
            rng = random.Random(seed_base + sh_bits * 100 + s_off)
            n_sh, _, _ = generate_balanced_semiprime(sh_bits, rng)
            f_sh = gnfs_base_m_poly(n_sh, degree=3)["f"]
            for b in range(40, 91):
                b_sm = _is_b_smooth(b, sm_input_primes)
                for a in range(100, 221):
                    if math.gcd(a, b) != 1:
                        continue
                    is_hit = _is_b_smooth(eval_homog_poly(f_sh, a, b), shell_primes)
                    tot_all += 1
                    hit_all += int(is_hit)
                    if b_sm and _is_b_smooth(a, sm_input_primes):
                        tot_sm += 1
                        hit_sm += int(is_hit)
        r_all = hit_all / max(1, tot_all)
        r_sm = hit_sm / max(1, tot_sm)
        shell_rows.append({
            "bits": sh_bits,
            "shell_tested_all": tot_all,
            "shell_hits_all": hit_all,
            "all_rate": round(r_all, 6),
            "shell_tested_smooth_in": tot_sm,
            "shell_hits_smooth_in": hit_sm,
            "smooth_in_rate": round(r_sm, 6),
            "starvation_ratio": round(r_all / max(1e-9, r_sm), 2),
        })

    return {
        "n_seeds": n_seeds,
        "b_smooth": b_smooth,
        "n_samples": n_samples,
        "rows": rows,
        "smooth_input_shell_audit": shell_rows,
    }


def run_gnfs_poly_selection_campaign(
    bits_list: tuple[int, ...] = (64, 80, 96, 112, 128),
    n_seeds: int = 5,
    seed_base: int = 9101,
    area_target: int = 60_000,
    b_smooth: int = 8_000,
) -> dict[str, Any]:
    """Compare GNFS polynomial families on matched balanced keys + live 2D sieved yield + 192b probe."""
    methods_summary: dict[str, list[dict[str, Any]]] = {
        "base_m_1_3": [],
        "kleinjung_rot_1_3": [],
        "lll_2_2": [],
        "lll_3_3": [],
        "smooth_input_probe": [],
    }

    for bits in bits_list:
        per_method: dict[str, list[dict[str, Any]]] = {k: [] for k in methods_summary}
        for s_off in range(n_seeds):
            seed = seed_base + bits * 100 + s_off
            rng = random.Random(seed)
            n, _, _ = generate_balanced_semiprime(bits, rng)

            p_base = gnfs_base_m_poly(n, degree=3)
            p_kln = gnfs_kleinjung_rotated_poly(n, degree=3, rot_u_range=4, rot_v_range=8)
            p_l22 = gnfs_lll_nonlinear_pair(n, degree=2, n_trials=10, seed=seed)
            p_l33 = gnfs_lll_nonlinear_pair(n, degree=3, n_trials=10, seed=seed + 17)

            # Verify algebraic resultant divisibility invariants
            for p_obj in (p_base, p_kln, p_l22, p_l33):
                res = exact_poly_resultant(p_obj["g"], p_obj["f"])
                assert res != 0 and (res % n) == 0, f"Resultant invariant failed for {p_obj['method']}"

            s_base = sieve_poly_pair_smoothness(p_base["g"], p_base["f"], skew=1.0, area_target=area_target, b_smooth=b_smooth)
            s_kln = sieve_poly_pair_smoothness(p_kln["g"], p_kln["f"], skew=min(64.0, p_kln["skew"]), area_target=area_target, b_smooth=b_smooth)
            s_l22 = sieve_poly_pair_smoothness(p_l22["g"], p_l22["f"], skew=1.0, area_target=area_target, b_smooth=b_smooth)
            s_l33 = sieve_poly_pair_smoothness(p_l33["g"], p_l33["f"], skew=1.0, area_target=area_target, b_smooth=b_smooth)
            s_smi = sieve_poly_pair_smoothness(p_kln["g"], p_kln["f"], skew=min(64.0, p_kln["skew"]), area_target=area_target, b_smooth=b_smooth, sample_smooth_inputs_only=True)

            per_method["base_m_1_3"].append({**s_base, "alpha": p_base["alpha"], "log_norm_joint": p_base["log_norm_g"] + p_base["log_norm_f"]})
            per_method["kleinjung_rot_1_3"].append({**s_kln, "alpha": p_kln["alpha"], "log_norm_joint": p_kln["log_norm_g"] + p_kln["log_norm_f"]})
            per_method["lll_2_2"].append({**s_l22, "alpha": p_l22["alpha"], "log_norm_joint": p_l22["log_norm_g"] + p_l22["log_norm_f"]})
            per_method["lll_3_3"].append({**s_l33, "alpha": p_l33["alpha"], "log_norm_joint": p_l33["log_norm_g"] + p_l33["log_norm_f"]})
            per_method["smooth_input_probe"].append({**s_smi, "alpha": p_kln["alpha"], "log_norm_joint": p_kln["log_norm_g"] + p_kln["log_norm_f"]})

        for mkey, records in per_method.items():
            med_joint = statistics.median(r["joint_smooth_rate"] for r in records)
            med_f = statistics.median(r["f_smooth_rate"] for r in records)
            med_cop = statistics.median(r["coprime_tested"] for r in records)
            med_js_cnt = statistics.median(r["joint_smooth"] for r in records)
            med_alpha = statistics.median(r["alpha"] for r in records)
            med_norm = statistics.median(r["log_norm_joint"] for r in records)
            methods_summary[mkey].append({
                "bits": bits,
                "n_seeds": n_seeds,
                "med_coprime_tested": int(med_cop),
                "med_joint_smooth_cnt": med_js_cnt,
                "med_joint_smooth_rate": round(med_joint, 7),
                "med_f_smooth_rate": round(med_f, 7),
                "med_alpha": round(med_alpha, 3),
                "med_log_norm_joint": round(med_norm, 2),
                "med_pairs_per_joint_smooth": round(1.0 / med_joint, 2) if med_joint > 0 else None,
                "med_pairs_per_f_smooth": round(1.0 / med_f, 2) if med_f > 0 else None,
            })

    # Run Scaling Falsifier on cost = pairs_per_joint_smooth (or pairs_per_f_smooth if zero)
    falsifiers: dict[str, Any] = {}
    for mkey, rows in methods_summary.items():
        b_j = [r["bits"] for r in rows if r["med_pairs_per_joint_smooth"] is not None]
        w_j = [r["med_pairs_per_joint_smooth"] for r in rows if r["med_pairs_per_joint_smooth"] is not None]
        if len(b_j) >= 4:
            falsifiers[mkey] = falsify_scaling_claim(b_j, w_j, name=f"{mkey} (joint)", work_unit="pairs")
        else:
            b_f = [r["bits"] for r in rows if r["med_pairs_per_f_smooth"] is not None]
            w_f = [r["med_pairs_per_f_smooth"] for r in rows if r["med_pairs_per_f_smooth"] is not None]
            falsifiers[mkey] = falsify_scaling_claim(b_f, w_f, name=f"{mkey} (alg-side)", work_unit="pairs")

    # 192-bit polynomial-quality crossover probe: compare joint (log_norm + alpha) & Dickman rate
    probe_192b: dict[str, Any] = {}
    p192_records: dict[str, list[dict[str, float]]] = {"base_m_1_3": [], "kleinjung_rot_1_3": [], "kleinjung_rot_1_4": [], "lll_2_2": [], "lll_3_3": []}
    for s_off in range(3):
        rng = random.Random(seed_base + 19200 + s_off)
        n192, _, _ = generate_balanced_semiprime(192, rng)
        for pkey, pobj in (
            ("base_m_1_3", gnfs_base_m_poly(n192, degree=3)),
            ("kleinjung_rot_1_3", gnfs_kleinjung_rotated_poly(n192, degree=3, rot_u_range=4, rot_v_range=8)),
            ("kleinjung_rot_1_4", gnfs_kleinjung_rotated_poly(n192, degree=4, rot_u_range=3, rot_v_range=6)),
            ("lll_2_2", gnfs_lll_nonlinear_pair(n192, degree=2, n_trials=12, seed=seed_base + 192 + s_off)),
            ("lll_3_3", gnfs_lll_nonlinear_pair(n192, degree=3, n_trials=12, seed=seed_base + 292 + s_off)),
        ):
            # Evaluate at sieve radius R ~ 10^4 (box scale 10^4 around skewness)
            log2_B192 = math.log2(100_000)
            s_use = pobj.get("skew", 1.0)
            lg_at_box = compute_skewed_log_norm(pobj["g"], s_use) + pobj["degree_g"] * math.log(10_000.0)
            lf_at_box = compute_skewed_log_norm(pobj["f"], s_use) + pobj["degree_f"] * math.log(10_000.0)
            eff_g_bits = (lg_at_box + pobj.get("alpha_g", 0.0)) / math.log(2.0)
            eff_f_bits = (lf_at_box + pobj.get("alpha_f", pobj["alpha"])) / math.log(2.0)
            pred_rate = dickman_rho(max(1.0, eff_g_bits) / log2_B192) * dickman_rho(max(1.0, eff_f_bits) / log2_B192)
            p192_records[pkey].append({
                "eff_joint_bits": eff_g_bits + eff_f_bits,
                "alpha": pobj["alpha"],
                "pred_rate": pred_rate,
            })

    for pkey, recs in p192_records.items():
        probe_192b[pkey] = {
            "med_eff_joint_bits": round(statistics.median(r["eff_joint_bits"] for r in recs), 2),
            "med_alpha": round(statistics.median(r["alpha"] for r in recs), 3),
            "med_dickman_pred_rate": round(statistics.median(r["pred_rate"] for r in recs), 9),
        }

    return {
        "n_seeds": n_seeds,
        "area_target": area_target,
        "b_smooth": b_smooth,
        "methods": methods_summary,
        "falsifiers": falsifiers,
        "probe_192b": probe_192b,
    }
