"""Track B: Unified 2048-bit Real-World RSA Cryptanalysis & Security Auditor.

Implements and benchmarks 9 real-world RSA vulnerability attacks + Clean 2048-bit Control:
1. Fleet Batch-GCD across 128 x 2048-bit keys (Bernstein product/remainder trees)
2. Fermat Close-Primes Attack (mod-64 QR prefiltered)
3. Pollard p-1 (smooth p-1) & Williams p+1 Lucas ladder (smooth p+1)
4. Adaptive Montgomery ECM (unbalanced small factor inside 2048-bit N)
5. Wiener Continued Fractions & C99 GMP-LLL Boneh-Durfee small private exponent d
6. C99 GMP-LLL Coppersmith Partial Prime Leakage (both MSB and LSB 58% leaked)
7. Cold-Boot DRAM Key Recovery (Heninger-Shacham PKCS#1 bit-slice beam search at 20%-30% decay)
"""

from __future__ import annotations

import math
import random
import statistics
import time
from typing import Any

import numpy as np

from research.factoring.boneh_durfee import boneh_durfee_factor, generate_small_d_rsa, wiener_attack
from research.factoring.classical_titans_lab import _get_primes
from research.factoring.coppersmith import find_small_integer_roots
from research.factoring.lll_bigint import lll_mpmath, lll_reduce_auto
from research.factoring.math_utils import (
    generate_balanced_semiprime,
    is_probable_prime,
    random_prime,
    tonelli_shanks,
    verify_factorization,
)
from research.factoring.native_lll import NATIVE_LLL_AVAILABLE, lll_gmp_c

_QR64_MASK: int = 0
for _k64 in range(64):
    _QR64_MASK |= 1 << ((_k64 * _k64) & 63)


# ---------------------------------------------------------------------------
# 1. Bernstein Product/Remainder Tree Batch-GCD
# ---------------------------------------------------------------------------


def batch_gcd_pool(moduli: list[int]) -> list[int]:
    """Compute gcd(N_i, prod_{j != i} N_j) for all N_i in O(M log^2 M) time."""
    m = len(moduli)
    if m == 0:
        return []
    if m == 1:
        return [1]

    # Bottom-up product tree
    tree: list[list[int]] = [list(moduli)]
    while len(tree[-1]) > 1:
        cur = tree[-1]
        nxt: list[int] = []
        for i in range(0, len(cur) - 1, 2):
            nxt.append(cur[i] * cur[i + 1])
        if len(cur) & 1:
            nxt.append(cur[-1])
        tree.append(nxt)

    # Top-down remainder tree modulo P_{node}^2
    rem: list[int] = tree[-1]
    for lvl in range(len(tree) - 2, -1, -1):
        nodes = tree[lvl]
        rem_next: list[int] = []
        for idx, val in enumerate(nodes):
            parent_r = rem[idx >> 1]
            rem_next.append(parent_r % (val * val))
        rem = rem_next

    out: list[int] = []
    for n, r in zip(moduli, rem):
        out.append(math.gcd(n, r // n))
    return out


# ---------------------------------------------------------------------------
# 2. Fermat Close-Primes & Williams p+1
# ---------------------------------------------------------------------------


def fermat_close_primes_attack(n: int, max_steps: int = 250_000) -> dict[str, Any]:
    """Split N = p*q via Fermat's difference of squares with mod-64 QR filter."""
    t0 = time.perf_counter()
    if (n & 1) == 0:
        return {"solved": True, "factor": 2, "steps": 0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
    a = math.isqrt(n)
    if a * a == n:
        return {"solved": True, "factor": a, "steps": 0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    a += 1
    b2 = a * a - n
    qr = _QR64_MASK
    isqrt = math.isqrt
    for step in range(1, max_steps + 1):
        if (qr >> (b2 & 63)) & 1:
            b = isqrt(b2)
            if b * b == b2:
                f = a - b
                if 1 < f < n and n % f == 0:
                    return {
                        "solved": True,
                        "factor": f,
                        "steps": step,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }
        b2 += (a << 1) + 1
        a += 1

    return {"solved": False, "factor": None, "steps": max_steps, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def _lucas_v_ladder(k: int, P: int, m: int) -> int:
    """Compute Lucas sequence V_k(P, 1) mod m via O(log k) Montgomery ladder."""
    if k == 0:
        return 2 % m
    if k == 1:
        return P % m
    v0 = P % m
    v1 = (P * P - 2) % m
    for bit in range(k.bit_length() - 2, -1, -1):
        if (k >> bit) & 1:
            v0 = (v0 * v1 - P) % m
            v1 = (v1 * v1 - 2) % m
        else:
            v1 = (v0 * v1 - P) % m
            v0 = (v0 * v0 - 2) % m
    return v0


def williams_pp1_attack(
    n: int,
    b1: int = 20_000,
    seeds: tuple[int, ...] = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31),
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    """Williams p+1 factorization using Lucas V_k sequences modulo N."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    primes = _get_primes(b1)

    for P_seed in seeds:
        if time.perf_counter() >= deadline:
            break
        v = P_seed % n
        for idx, p in enumerate(primes):
            pe = p
            while pe * p <= b1:
                pe *= p
            v = _lucas_v_ladder(pe, v, n)
            if (idx & 63) == 63 or idx + 1 == len(primes):
                g = math.gcd((v - 2) % n, n)
                if 1 < g < n:
                    return {
                        "solved": True,
                        "factor": g,
                        "seed": P_seed,
                        "b1": b1,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }
                if g == n:
                    break
                if time.perf_counter() >= deadline:
                    break

    return {"solved": False, "factor": None, "b1": b1, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


# ---------------------------------------------------------------------------
# 3. C99 GMP-LLL Coppersmith Partial Prime Exposure (MSB & LSB on 2048-bit)
# ---------------------------------------------------------------------------


def _poly_mul(a: list[int], b: list[int]) -> list[int]:
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                res[i + j] += ai * bj
    return res


def coppersmith_high_bits_c99(
    n: int,
    p_known: int,
    unknown_bits: int,
    mode: str = "msb",
    m: int | None = None,
    t: int | None = None,
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Factor RSA N in polynomial time using C99 GMP-LLL when >=55% MSB or LSB of p are known."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    n_bits = n.bit_length()
    half_bits = n_bits // 2

    if mode == "msb":
        m = 4 if m is None else m
        t = 4 if t is None else t
        X = 1 << max(1, unknown_bits - 1)
        p_approx = p_known + (X if unknown_bits >= 2 else 0)
        shift_mul = 1
        f = [p_approx % n, 1]
    elif mode == "lsb":
        m = 3 if m is None else m
        t = 4 if t is None else t
        lsb_bits = max(1, half_bits - unknown_bits)
        mask_lsb = (1 << lsb_bits) - 1
        p_lsb = p_known & mask_lsb
        X = 1 << max(1, unknown_bits - 1)
        p_approx = p_lsb + ((X if unknown_bits >= 2 else 0) << lsb_bits)
        shift_mul = 1 << lsb_bits
        if math.gcd(shift_mul, n) != 1:
            g = math.gcd(shift_mul, n)
            if 1 < g < n:
                return {"solved": True, "factor": g, "mode": mode, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
        inv_2k = pow(shift_mul, -1, n)
        f = [(p_approx * inv_2k) % n, 1]
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    d = m + t
    f_pows: list[list[int]] = [[1]]
    for _ in range(m):
        f_pows.append(_poly_mul(f_pows[-1], f))

    x_pows = [pow(X, i) for i in range(d)]
    rows: list[list[int]] = []
    for k in range(m):
        nk = pow(n, m - k)
        coeffs = f_pows[k]
        rows.append([coeffs[i] * nk * x_pows[i] if i < len(coeffs) else 0 for i in range(d)])
    for j in range(t):
        base = f_pows[m]
        rows.append([base[i - j] * x_pows[i] if 0 <= (i - j) < len(base) else 0 for i in range(d)])

    def _scan_reduced(mat: list[list[int]]) -> int | None:
        for row in mat[: min(4, d)]:
            poly_coeffs = [row[i] // x_pows[i] for i in range(d)]
            roots = find_small_integer_roots(poly_coeffs, X)
            for rt in roots:
                cand = p_approx + shift_mul * rt
                g = math.gcd(cand, n)
                if 1 < g < n:
                    other = n // g
                    fac = g if is_probable_prime(g) else other
                    if n % fac == 0 and is_probable_prime(fac):
                        return fac
        return None

    if mode == "msb":
        prec_bits = max(256, n_bits // 2 + 128)
        reduced = lll_gmp_c(rows, delta=0.99, prec_bits=prec_bits) if NATIVE_LLL_AVAILABLE else lll_reduce_auto(rows, delta=0.99)
        fac = _scan_reduced(reduced)
        if fac is not None:
            return {
                "solved": True,
                "factor": fac,
                "mode": mode,
                "dim": d,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
        return {"solved": False, "factor": None, "mode": mode, "dim": d, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    # Exact integer lower-triangular pre-reduction for LSB basis before LLL
    for i in range(1, d):
        for j in range(i - 1, -1, -1):
            diag = rows[j][j]
            if diag == 0:
                continue
            val = rows[i][j]
            q = (val + diag // 2) // diag if val >= 0 else -((-val + diag // 2) // diag)
            if q:
                ri, rj = rows[i], rows[j]
                for c in range(j + 1):
                    ri[c] -= q * rj[c]

    max_r = max((abs(v).bit_length() for r in rows for v in r if v), default=n_bits)
    min_diag = min((abs(rows[i][i]).bit_length() for i in range(d) if rows[i][i]), default=0)
    prec_bits = max(256, ((max_r - min_diag + 512 + 255) // 256) * 256)

    cur = rows
    max_passes = 5
    for pass_idx in range(max_passes):
        if time.perf_counter() >= deadline:
            break
        cur = (
            lll_gmp_c(cur, delta=0.99, prec_bits=prec_bits)
            if NATIVE_LLL_AVAILABLE
            else lll_mpmath(cur, prec=max(2048, prec_bits // 2))
        )
        b0 = max((abs(v).bit_length() for v in cur[0] if v), default=0)
        if b0 < m * half_bits + 64 or pass_idx == max_passes - 1:
            fac = _scan_reduced(cur)
            if fac is not None:
                return {
                    "solved": True,
                    "factor": fac,
                    "mode": mode,
                    "dim": d,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                }

    return {"solved": False, "factor": None, "mode": mode, "dim": d, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


# ---------------------------------------------------------------------------
# 4. Heninger-Shacham Cold-Boot DRAM Key Recovery on 2048-bit RSA
# ---------------------------------------------------------------------------


def corrupt_cold_boot_key(
    p: int,
    q: int,
    d: int,
    dp: int,
    dq: int,
    decay_rate: float,
    rng: random.Random,
    flip_0to1: float = 0.001,
) -> dict[str, int]:
    """Simulate asymmetric DRAM Cold-Boot decay (1->0 at `decay_rate`, rare 0->1 noise)."""
    def _corrupt(val: int, n_bits: int) -> int:
        out = 0
        for i in range(n_bits):
            bit = (val >> i) & 1
            if bit == 1:
                kept = 0 if rng.random() < decay_rate else 1
            else:
                kept = 1 if rng.random() < flip_0to1 else 0
            if kept:
                out |= 1 << i
        return out

    return {
        "p_noisy": _corrupt(p, p.bit_length()),
        "q_noisy": _corrupt(q, q.bit_length()),
        "d_noisy": _corrupt(d, (p * q).bit_length()),
        "dp_noisy": _corrupt(dp, p.bit_length()),
        "dq_noisy": _corrupt(dq, q.bit_length()),
    }


def _recover_cold_boot_k(n: int, e: int, d_noisy: int, decay_rate: float) -> int:
    """Recover exact multiplier k in 1..e-1 from top 512 bits of d_noisy."""
    n_bits = n.bit_length()
    top_w = 512
    sh_top = max(0, n_bits - top_w)
    sh_64 = max(0, n_bits - 64)

    d_top = d_noisy >> sh_top
    d_64 = (d_noisy >> sh_64) & ((1 << 64) - 1)

    ks = np.arange(1, e, dtype=np.int64)
    step64 = ((n << 64) // (e << sh_64)) if sh_64 >= 64 else 0
    _ = step64

    # Exact top-64 prefilter using Python ints or NumPy uint64 modular scan, then 512b LLR
    p01 = 0.001
    p10 = max(1e-4, min(0.95, float(decay_rate)))
    w_zero_to_one = math.log(p01 / (1.0 - p01))   # ~ -6.9 per impossible 0->1 error
    w_one_to_zero = math.log(p10 / (1.0 - p10))   # ~ -1.38 at 20% decay, -0.85 at 30%

    best_k = 1
    best_ll = -1e18
    for k in range(1, e):
        d_approx = (k * n) // e
        cand_64 = (d_approx >> sh_64) & ((1 << 64) - 1)
        bad01_fast = ((~cand_64) & d_64).bit_count()
        if bad01_fast > 2:
            continue
        cand_top = d_approx >> sh_top
        n_0to1 = ((~cand_top) & d_top).bit_count()
        n_1to0 = (cand_top & (~d_top)).bit_count()
        ll = n_0to1 * w_zero_to_one + n_1to0 * w_one_to_zero
        if ll > best_ll:
            best_ll = ll
            best_k = k
    return best_k


def _solve_kp_kq_mod_prime(k: int, n: int, e: int) -> tuple[int, int]:
    """Solve x^2 - S*x + P ≡ 0 (mod prime e) where S = k*(N - 1) + 1 and P = -k."""
    S = (k * (n - 1) + 1) % e
    P = (-k) % e
    disc = (S * S - 4 * P) % e
    sq = 0 if disc == 0 else tonelli_shanks(disc, e)
    inv2 = pow(2, -1, e)
    r1 = ((S + sq) * inv2) % e
    r2 = ((S - sq) * inv2) % e
    return r1, r2


def cold_boot_key_recovery(
    n: int,
    e: int,
    p_noisy: int,
    q_noisy: int,
    d_noisy: int,
    dp_noisy: int,
    dq_noisy: int,
    decay_rate: float = 0.20,
    beam_width: int = 64,
    flip_0to1: float = 0.001,
) -> dict[str, Any]:
    """Recover exact 2048-bit RSA primes (p, q) from cold-boot decayed PKCS#1 RAM."""
    t0 = time.perf_counter()
    n_bits = n.bit_length()
    half_bits = n_bits // 2
    p10 = max(1e-4, min(0.95, float(decay_rate)))
    p01 = max(1e-5, float(flip_0to1))

    # Precompute 2-state log-likelihood delta for (pred_bit, noisy_bit)
    ll_tbl = (
        (math.log(1.0 - p01), math.log(p01)),  # pred = 0, noisy in {0, 1}
        (math.log(p10), math.log(1.0 - p10)),  # pred = 1, noisy in {0, 1}
    )

    k = _recover_cold_boot_k(n, e, d_noisy, p10)
    kp_a, kq_a = _solve_kp_kq_mod_prime(k, n, e)

    # All 5 RSA secrets are odd -> bit 0 is 1
    orderings = [(kp_a, kq_a)]
    if kp_a != kq_a:
        orderings.append((kq_a, kp_a))

    max_slice = half_bits + 2
    for kp, kq in orderings:
        # Check initial consistency? At bit 0: p=1, q=1, d=1, dp=1, dq=1
        beam: list[tuple[float, int, int, int, int, int]] = [(0.0, 1, 1, 1, 1, 1)]
        for i in range(1, max_slice):
            bit_sh = 1 << i
            n_mask = (1 << (i + 1)) - 1
            np_bit = (p_noisy >> i) & 1
            nq_bit = (q_noisy >> i) & 1
            nd_bit = (d_noisy >> i) & 1
            ndp_bit = (dp_noisy >> i) & 1
            ndq_bit = (dq_noisy >> i) & 1

            n_masked = n & n_mask
            rhs_d_const = 1 + k * (n + 1)

            nxt_beam: list[tuple[float, int, int, int, int, int]] = []
            for score, p_lo, q_lo, d_lo, dp_lo, dq_lo in beam:
                ed_lo = e * d_lo
                edp_lo = e * dp_lo
                edq_lo = e * dq_lo
                for bp in (0, 1):
                    p_new = p_lo | (bp << i)
                    # bdp is uniquely fixed by e*dp ≡ 1 + kp*(p - 1) mod 2^(i+1)
                    bdp = (((1 + kp * (p_new - 1) - edp_lo) & n_mask) >> i) & 1
                    dp_new = dp_lo | (bdp << i)
                    s_p = score + ll_tbl[bp][np_bit] + ll_tbl[bdp][ndp_bit]
                    for bq in (0, 1):
                        q_new = q_lo | (bq << i)
                        if ((p_new * q_new - n_masked) & n_mask) != 0:
                            continue
                        bd = (((rhs_d_const - k * (p_new + q_new) - ed_lo) & n_mask) >> i) & 1
                        bdq = (((1 + kq * (q_new - 1) - edq_lo) & n_mask) >> i) & 1
                        s_tot = s_p + ll_tbl[bq][nq_bit] + ll_tbl[bd][nd_bit] + ll_tbl[bdq][ndq_bit]
                        nxt_beam.append((s_tot, p_new, q_new, d_lo | (bd << i), dp_new, dq_lo | (bdq << i)))

            if not nxt_beam:
                break
            if len(nxt_beam) > beam_width:
                nxt_beam.sort(key=lambda t: t[0], reverse=True)
                beam = nxt_beam[:beam_width]
            else:
                beam = nxt_beam

            if i >= half_bits - 4:
                for _sc, p_cand, q_cand, _d, _dp, _dq in beam:
                    if 1 < p_cand < n and n % p_cand == 0:
                        q_true = n // p_cand
                        if verify_factorization(n, {p_cand: 1, q_true: 1}):
                            return {
                                "solved": True,
                                "factor": min(p_cand, q_true),
                                "k_recovered": k,
                                "bit_resolved": i,
                                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                            }

    return {"solved": False, "factor": None, "k_recovered": k, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def pollard_pm1_fast(n: int, b1: int = 25_000, timeout_s: float = 1.5) -> dict[str, Any]:
    """Fast Stage-1 Pollard p-1 check optimized for 2048-bit moduli."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    primes = _get_primes(b1)
    a = 2 % n
    for idx, p in enumerate(primes):
        pe = p
        while pe * p <= b1:
            pe *= p
        a = pow(a, pe, n)
        if (idx & 63) == 63 or idx + 1 == len(primes):
            g = math.gcd(a - 1, n)
            if 1 < g < n:
                return {"solved": True, "factor": g, "b1": b1, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
            if g == n or time.perf_counter() >= deadline:
                break
    return {"solved": False, "factor": None, "b1": b1, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def ecm_small_factor_attack(n: int, timeout_s: float = 2.0) -> dict[str, Any]:
    """Progressive small-factor Montgomery ECM suited for detecting <=44b factors inside 2048b N."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    rng = random.Random(n & 0xFFFFFFFF)

    def xdbl(X: int, Z: int, a24: int) -> tuple[int, int]:
        u = (X + Z) % n
        u = (u * u) % n
        v = (X - Z) % n
        v = (v * v) % n
        diff = (u - v) % n
        return (u * v) % n, (diff * (v + a24 * diff)) % n

    def xadd(Xp: int, Zp: int, Xq: int, Zq: int, Xd: int, Zd: int) -> tuple[int, int]:
        u = ((Xp - Zp) * (Xq + Zq)) % n
        v = ((Xp + Zp) * (Xq - Zq)) % n
        add = (u + v) % n
        sub = (u - v) % n
        return (Zd * add * add) % n, (Xd * sub * sub) % n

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

    schedule = [(8, 600, 12_000), (16, 2_500, 60_000), (24, 10_000, 250_000)]
    all_primes = _get_primes(schedule[-1][2])
    D = 210

    for num_curves, b1, b2 in schedule:
        for _ in range(num_curves):
            if time.perf_counter() >= deadline:
                return {"solved": False, "factor": None, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
            sigma = rng.randrange(6, 1 << 60)
            u = (sigma * sigma - 5) % n
            v = (4 * sigma) % n
            X = pow(u, 3, n)
            Z = pow(v, 3, n)
            a24_den = (16 * X * v) % n
            try:
                inv_den = pow(a24_den, -1, n)
            except ValueError:
                g = math.gcd(a24_den, n)
                if 1 < g < n:
                    return {"solved": True, "factor": g, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
                continue
            a24 = (pow((v - u) % n, 3, n) * ((3 * u + v) % n) * inv_den) % n

            p_idx = 0
            while p_idx < len(all_primes) and all_primes[p_idx] <= b1:
                p = all_primes[p_idx]
                pe = p
                while pe * p <= b1:
                    pe *= p
                X, Z = xmul(pe, X, Z, a24)
                p_idx += 1
                if (p_idx & 63) == 0 and time.perf_counter() >= deadline:
                    return {"solved": False, "factor": None, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
            g = math.gcd(Z, n)
            if 1 < g < n:
                return {"solved": True, "factor": g, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
            if g == n:
                continue

            P1 = (X, Z)
            P2 = xdbl(X, Z, a24)
            baby = {1: P1, 2: P2}
            prev_pt, cur_pt = P1, P2
            for j in range(3, D // 2 + 1):
                nxt_pt = xadd(cur_pt[0], cur_pt[1], P1[0], P1[1], prev_pt[0], prev_pt[1])
                baby[j] = nxt_pt
                prev_pt, cur_pt = cur_pt, nxt_pt
            DP = xmul(D, X, Z, a24)
            k_min = max(1, (b1 - D // 2) // D)
            Q_prev = xmul(max(0, k_min - 1) * D, X, Z, a24) if k_min > 1 else (1, 0)
            Q_cur = xmul(k_min * D, X, Z, a24)
            acc = 1
            cur_k = k_min
            while p_idx < len(all_primes) and all_primes[p_idx] <= b2:
                q = all_primes[p_idx]
                p_idx += 1
                rem = q % D
                target_k, j = (q // D, rem) if rem <= D // 2 else (q // D + 1, D - rem)
                if j == 0 or j not in baby:
                    continue
                while cur_k < target_k:
                    Q_next = xadd(Q_cur[0], Q_cur[1], DP[0], DP[1], Q_prev[0], Q_prev[1])
                    Q_prev, Q_cur = Q_cur, Q_next
                    cur_k += 1
                Bj = baby[j]
                acc = (acc * ((Q_cur[0] * Bj[1] - Bj[0] * Q_cur[1]) % n)) % n
                if (p_idx & 63) == 0:
                    g = math.gcd(acc, n)
                    if 1 < g < n:
                        return {"solved": True, "factor": g, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
            g = math.gcd(acc, n)
            if 1 < g < n:
                return {"solved": True, "factor": g, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    return {"solved": False, "factor": None, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


# ---------------------------------------------------------------------------
# 5. Unified 2048-bit Security Auditor + 10-Scenario Real-World Campaign
# ---------------------------------------------------------------------------


def audit_rsa_key(
    n: int,
    e: int = 65537,
    hints: dict[str, Any] | None = None,
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Automated prioritized cryptanalysis pipeline against a target RSA public key (plus optional side-channel hints)."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    stages_tried: list[str] = []
    h = hints or {}

    def _finish(fac: int | None, attack: str | None) -> dict[str, Any]:
        if fac is not None and 1 < fac < n and n % fac == 0:
            other = n // fac
            facs = {fac: 1, other: 1}
            if verify_factorization(n, facs):
                return {
                    "cracked": True,
                    "attack_used": attack,
                    "factors": facs,
                    "verified": True,
                    "stages_tried": stages_tried,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                }
        return {
            "cracked": False,
            "attack_used": None,
            "factors": None,
            "verified": False,
            "stages_tried": stages_tried,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # Stage 1: Cold-Boot DRAM Dump
    if "cold_boot" in h:
        stages_tried.append("cold_boot_heninger_shacham")
        cb = h["cold_boot"]
        res = cold_boot_key_recovery(
            n,
            e,
            cb["p_noisy"],
            cb["q_noisy"],
            cb["d_noisy"],
            cb["dp_noisy"],
            cb["dq_noisy"],
            decay_rate=float(cb.get("decay_rate", 0.20)),
        )
        if res["solved"]:
            return _finish(res["factor"], "Cold-Boot Heninger-Shacham")

    # Stage 2: Coppersmith Partial Prime Leakage (MSB or LSB)
    if "p_msb" in h:
        stages_tried.append("coppersmith_msb_c99")
        res = coppersmith_high_bits_c99(n, h["p_msb"], int(h["unknown_bits"]), mode="msb", m=4, t=4)
        if res["solved"]:
            return _finish(res["factor"], "Coppersmith MSB (C99 LLL)")
    if "p_lsb" in h:
        stages_tried.append("coppersmith_lsb_c99")
        res = coppersmith_high_bits_c99(
            n,
            h["p_lsb"],
            int(h["unknown_bits"]),
            mode="lsb",
            timeout_s=min(6.0, max(1.0, deadline - time.perf_counter())),
        )
        if res["solved"]:
            return _finish(res["factor"], "Coppersmith LSB (C99 LLL)")

    # Stage 3: Fermat Close Primes
    stages_tried.append("fermat_close_primes")
    f_res = fermat_close_primes_attack(n, max_steps=40_000)
    if f_res["solved"]:
        return _finish(f_res["factor"], "Fermat Close Primes")

    # Stage 4: Wiener Continued Fractions
    stages_tried.append("wiener_cf")
    w_res = wiener_attack(n, e)
    if w_res["solved"]:
        return _finish(w_res["factor"], "Wiener Continued Fractions")

    # Stage 5: C99 Boneh-Durfee Small d (when e is large, close to N)
    if e.bit_length() >= n.bit_length() - 24 and time.perf_counter() < deadline:
        stages_tried.append("boneh_durfee_c99")
        bd_res = boneh_durfee_factor(
            n, e, delta_bound=0.265, m=5, use_hillclimb=True, use_native_resultant=True
        )
        if bd_res["solved"]:
            return _finish(bd_res["factor"], "Boneh-Durfee (C99 LLL)")

    # Stage 6: Smooth p-1 & Williams p+1
    if time.perf_counter() < deadline:
        stages_tried.append("pollard_pm1")
        rem = max(0.1, deadline - time.perf_counter())
        pm_res = pollard_pm1_fast(n, b1=25_000, timeout_s=min(1.0, 0.25 * rem))
        if pm_res["solved"]:
            return _finish(pm_res["factor"], "Pollard p-1")

    if time.perf_counter() < deadline:
        stages_tried.append("williams_pp1")
        rem = max(0.1, deadline - time.perf_counter())
        pp_res = williams_pp1_attack(n, b1=20_000, timeout_s=min(3.0, 0.55 * rem))
        if pp_res["solved"]:
            return _finish(pp_res["factor"], "Williams p+1 (Lucas)")

    # Stage 7: Progressive ECM for unbalanced small prime factors
    rem_t = deadline - time.perf_counter()
    if rem_t > 0.15:
        stages_tried.append("ecm_adaptive")
        ecm_res = ecm_small_factor_attack(n, timeout_s=min(3.5, rem_t))
        if ecm_res["solved"]:
            return _finish(ecm_res["factor"], "Adaptive ECM (X:Z)")

    return _finish(None, None)


def _generate_smooth_pm1_or_pp1_2048b(sign: int, b_smooth: int, rng: random.Random) -> tuple[int, int, int]:
    """Generate 2048-bit RSA modulus where p +/- 1 is B-smooth and q is random 1024-bit prime."""
    primes = [p for p in _get_primes(b_smooth) if p >= 3]
    mid_pool = [p for p in primes if p <= 16_000]
    while True:
        val = 4
        used_big: set[int] = set()
        while val.bit_length() < 1006:
            pf = rng.choice(mid_pool)
            if pf > 150 and pf in used_big:
                continue
            used_big.add(pf)
            val *= pf
        found_p = None
        for small_tail in primes[:80]:
            if small_tail > 150 and small_tail in used_big:
                continue
            cand_m = val * small_tail
            if cand_m.bit_length() < 1022:
                continue
            cand_p = cand_m + 1 if sign == -1 else cand_m - 1
            if cand_p.bit_length() == 1024 and is_probable_prime(cand_p):
                found_p = cand_p
                break
        if found_p is None:
            continue
        q = random_prime(1024, rng)
        n = found_p * q
        if found_p != q and n.bit_length() == 2048 and math.gcd(65537, (found_p - 1) * (q - 1)) == 1:
            return n, min(found_p, q), max(found_p, q)


def run_rsa_2048_auditor_campaign(n_seeds: int = 3, seed_base: int = 9601) -> dict[str, Any]:
    """Benchmark Unified 2048-bit RSA Auditor across 9 attack flaws + Clean 2048b Control."""
    scenarios: list[dict[str, Any]] = []

    # 1. Fleet Batch-GCD: 128 x 2048-bit keys (4 shared prime pairs = 8 vulnerable + 120 clean)
    rng_bg = random.Random(seed_base + 1)
    fleet_moduli: list[int] = []
    for _ in range(4):
        while True:
            sp = random_prime(1024, rng_bg)
            c1 = random_prime(1024, rng_bg)
            c2 = random_prime(1024, rng_bg)
            if sp != c1 and sp != c2 and (sp * c1).bit_length() == 2048 and (sp * c2).bit_length() == 2048:
                fleet_moduli.extend([sp * c1, sp * c2])
                break
    while len(fleet_moduli) < 128:
        n_mod, _, _ = generate_balanced_semiprime(2048, rng_bg)
        fleet_moduli.append(n_mod)
    t_bg0 = time.perf_counter()
    bg_gcds = batch_gcd_pool(fleet_moduli)
    bg_ms = (time.perf_counter() - t_bg0) * 1000.0
    bg_vuln_cracked = sum(1 for g, mod in zip(bg_gcds[:8], fleet_moduli[:8]) if 1 < g < mod and mod % g == 0)
    bg_false_pos = sum(1 for g, mod in zip(bg_gcds[8:], fleet_moduli[8:]) if g != 1)
    scenarios.append({
        "key": "batch_gcd_128",
        "label": "Fleet Batch-GCD (128x 2048b)",
        "flaw": "Shared entropy prime in 8/128 keys",
        "trials": 8,
        "cracked": bg_vuln_cracked,
        "false_positives": bg_false_pos,
        "median_ms": round(bg_ms, 2),
        "status": "CRACKED" if bg_vuln_cracked == 8 and bg_false_pos == 0 else "PARTIAL",
    })

    def _run_case_list(sc_key: str, label: str, flaw: str, cases: list[tuple[int, int, dict[str, Any] | None]], to_s: float = 8.0) -> None:
        cracked = 0
        ts: list[float] = []
        for n_val, e_val, h_val in cases:
            assert n_val.bit_length() == 2048
            res = audit_rsa_key(n_val, e=e_val, hints=h_val, timeout_s=to_s)
            if res["cracked"] and res["verified"]:
                cracked += 1
            ts.append(res["elapsed_ms"])
        scenarios.append({
            "key": sc_key,
            "label": label,
            "flaw": flaw,
            "trials": len(cases),
            "cracked": cracked,
            "median_ms": round(statistics.median(ts), 2),
            "status": "CRACKED" if cracked == len(cases) else ("SECURE" if sc_key == "clean_2048b" and cracked == 0 else "PARTIAL"),
        })

    # 2. Close Primes 2048b (|p - q| ~ 2^516)
    close_cases = []
    for i in range(n_seeds):
        rng = random.Random(seed_base + 200 + i)
        while True:
            cand = (rng.getrandbits(1024) | (3 << 1022) | 1)
            if is_probable_prime(cand):
                p = cand
                break
        q = p + (rng.getrandbits(516) | 2)
        if (q & 1) == 0:
            q += 1
        while not is_probable_prime(q):
            q += 2
        n = p * q
        close_cases.append((n, 65537, None))
    _run_case_list("fermat_close", "Close Primes (2048b)", "|p - q| ~ N^0.25 (~516b diff)", close_cases)

    # 3. Smooth p-1 (2048b)
    pm1_cases = []
    for i in range(n_seeds):
        n_val, _, _ = _generate_smooth_pm1_or_pp1_2048b(-1, 18_000, random.Random(seed_base + 300 + i))
        pm1_cases.append((n_val, 65537, None))
    _run_case_list("pollard_pm1", "Smooth p-1 (2048b)", "p-1 is 18,000-smooth", pm1_cases)

    # 4. Smooth p+1 (2048b)
    pp1_cases = []
    for i in range(n_seeds):
        n_val, _, _ = _generate_smooth_pm1_or_pp1_2048b(+1, 18_000, random.Random(seed_base + 400 + i))
        pp1_cases.append((n_val, 65537, None))
    _run_case_list("williams_pp1", "Smooth p+1 (2048b)", "p+1 is 18,000-smooth", pp1_cases)

    # 5. Unbalanced Small Factor (32b in 2048b)
    ecm_cases = []
    for i in range(n_seeds):
        rng = random.Random(seed_base + 500 + i)
        while True:
            p = random_prime(32, rng)
            q = random_prime(2016, rng)
            n = p * q
            if n.bit_length() == 2048:
                ecm_cases.append((n, 65537, None))
                break
    _run_case_list("ecm_unbalanced", "Unbalanced Prime (2048b)", "32b factor x 2016b prime", ecm_cases)

    # 6. Wiener Small Private Key (delta = 0.24 on 2048b)
    wiener_cases = []
    for i in range(n_seeds):
        d_info = generate_small_d_rsa(2048, 0.24, random.Random(seed_base + 600 + i))
        wiener_cases.append((int(d_info["n"]), int(d_info["e"]), None))
    _run_case_list("wiener_small_d", "Wiener Small d (2048b)", "d ≈ N^0.24", wiener_cases)

    # 7. C99 Boneh-Durfee Small Private Key (delta = 0.262 on 2048b)
    bd_cases = []
    for i in range(n_seeds):
        d_info = generate_small_d_rsa(2048, 0.262, random.Random(seed_base + 700 + i))
        bd_cases.append((int(d_info["n"]), int(d_info["e"]), None))
    _run_case_list("boneh_durfee", "Boneh-Durfee C99 (2048b)", "d ≈ N^0.262 (past Wiener)", bd_cases)

    # 8. C99 Coppersmith MSB & LSB Partial Prime Exposure (2048b, 58% leaked)
    msb_cases = []
    lsb_cases = []
    for i in range(n_seeds):
        rng = random.Random(seed_base + 800 + i)
        n_c, p_c, _ = generate_balanced_semiprime(2048, rng)
        unk = 430  # 594 / 1024 = 58.0% known bits
        msb_cases.append((n_c, 65537, {"p_msb": (p_c >> unk) << unk, "unknown_bits": unk}))
        lsb_bits = p_c.bit_length() - unk
        lsb_cases.append((n_c, 65537, {"p_lsb": p_c & ((1 << lsb_bits) - 1), "unknown_bits": unk}))
    _run_case_list("coppersmith_msb", "Coppersmith MSB (2048b)", "58% high bits of p leaked", msb_cases)
    _run_case_list("coppersmith_lsb", "Coppersmith LSB (2048b)", "58% low bits of p leaked", lsb_cases)

    # 9. Cold-Boot DRAM Key Recovery (20% and 30% decay on 2048b PKCS#1)
    for dec_pct in (20, 30):
        dec = dec_pct / 100.0
        cb_cases = []
        for i in range(n_seeds):
            rng = random.Random(seed_base + 900 + dec_pct * 10 + i)
            while True:
                n_cb, p_cb, q_cb = generate_balanced_semiprime(2048, rng)
                phi = (p_cb - 1) * (q_cb - 1)
                if math.gcd(65537, phi) == 1:
                    break
            d_cb = pow(65537, -1, phi)
            dp_cb = d_cb % (p_cb - 1)
            dq_cb = d_cb % (q_cb - 1)
            noisy = corrupt_cold_boot_key(p_cb, q_cb, d_cb, dp_cb, dq_cb, dec, rng)
            noisy["decay_rate"] = dec
            cb_cases.append((n_cb, 65537, {"cold_boot": noisy}))
        _run_case_list(f"cold_boot_{dec_pct}", f"Cold-Boot {dec_pct}% Decay (2048b)", f"PKCS#1 RAM {dec_pct}% 1->0 decay", cb_cases)

    # 10. Clean Healthy 2048-bit Balanced RSA Control (0 leaks)
    clean_cases = []
    for i in range(n_seeds):
        rng = random.Random(seed_base + 990 + i)
        n_ok, _, _ = generate_balanced_semiprime(2048, rng)
        clean_cases.append((n_ok, 65537, None))
    _run_case_list("clean_2048b", "Clean Healthy RSA (2048b)", "No side-channel, e=65537", clean_cases, to_s=2.5)

    return {
        "n_seeds": n_seeds,
        "scenarios": scenarios,
    }
