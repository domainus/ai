"""Track A: Moonshot Non-Smoothness Probes & 2D Root-Sieved Evolved GNFS Poly Lab.

Tests whether any non-smooth algebraic signal separates balanced RSA semiprimes
N = p*q from random primes P without cheating (zero oracle leaks), and benchmarks
a 2D modular Root-Sieve GNFS polynomial selector against Kleinjung+Rotation and Base-m:
1. Class Group Non-Smoothness Probe (local walk stats vs 24b ambiguity pos-control)
2. Elliptic Curve Torsion & Residue Probe (Montgomery ladder vs CRT torsion control)
3. Quadratic Form / Cornacchia Norm Probe (2048b root-given split vs zero-leak exp search)
4. 2D Modular Root-Sieved Evolved GNFS Poly Selection (`gnfs_root_sieve_evolved_poly`)
"""

from __future__ import annotations

import math
import random
import statistics
import time
from typing import Any

import numpy as np

from research.factoring.classical_titans_lab import (
    _get_primes,
    class_group_factor,
    compute_murphy_alpha,
    compute_skewed_log_norm,
    dickman_rho,
    eval_poly,
    exact_poly_resultant,
    falsify_scaling_claim,
    gnfs_base_m_poly,
    gnfs_kleinjung_rotated_poly,
    optimize_skewness,
    qf_compose,
    qf_extract_ambiguous_factor,
    qf_identity,
    qf_reduce,
    sieve_poly_pair_smoothness,
    _balanced_base_m_coeffs,
)
from research.factoring.math_utils import (
    _integer_kth_root,
    generate_balanced_semiprime,
    is_probable_prime,
    legendre_symbol,
    random_prime,
    tonelli_shanks,
    verify_factorization,
)


def _jacobi_symbol(a: int, n: int) -> int:
    """Compute Jacobi symbol (a / n) in {-1, 0, 1} for positive odd n."""
    a %= n
    t = 1
    while a != 0:
        tz = (a & -a).bit_length() - 1
        if tz:
            a >>= tz
            r8 = n & 7
            if (tz & 1) and (r8 == 3 or r8 == 5):
                t = -t
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            t = -t
        a %= n
    return t if n == 1 else 0


def _welch_z(xs: list[float], ys: list[float]) -> float:
    """Compute two-sample z-statistic comparing means of xs and ys."""
    if len(xs) < 2 or len(ys) < 2:
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    vx = statistics.variance(xs) / len(xs)
    vy = statistics.variance(ys) / len(ys)
    denom = math.sqrt(max(1e-18, vx + vy))
    return (mx - my) / denom


# ---------------------------------------------------------------------------
# 1. Class Group Non-Smoothness Probe
# ---------------------------------------------------------------------------


def _sample_class_group_walk_stats(
    m: int,
    walk_steps: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Perform a short walk in Cl(-k*m) and measure form norms, tiny-form hits, and L(1, chi)."""
    k = 1 if ((-m) & 3) == 1 else 3
    delta = -k * m
    ident = qf_identity(delta)
    delta_half_bits = max(1.0, 0.5 * abs(delta).bit_length())
    tiny_thresh_bits = max(2, abs(delta).bit_length() // 4)
    small_primes = _get_primes(197)

    gens: list[tuple[int, int, int]] = []
    l1_proxy = 0.0
    for p in small_primes[1:]:
        if delta % p == 0:
            continue
        leg = legendre_symbol(delta, p)
        if p <= 97:
            l1_proxy += leg / math.sqrt(p)
        if leg == 1 and len(gens) < 4:
            r0 = tonelli_shanks(delta, p)
            b = r0 if (r0 & 1) else (p - r0)
            c = (b * b - delta) // (4 * p)
            f = qf_reduce(p, b, c)
            if f != ident:
                gens.append(f)

    if not gens:
        return {"mean_norm_frac": 0.5, "tiny_frac": 0.0, "l1_proxy": l1_proxy, "ambig_split": False}

    cur = gens[0]
    norm_fracs: list[float] = []
    tiny_hits = 0
    ambig_split = False
    for step in range(walk_steps):
        g_step = gens[step % len(gens)] if step < len(gens) else rng.choice(gens)
        cur = qf_compose(cur, g_step, delta)
        a_bits = max(1, cur[0].bit_length())
        norm_fracs.append(a_bits / delta_half_bits)
        if a_bits <= tiny_thresh_bits:
            tiny_hits += 1
        if not is_probable_prime(m):
            fac = qf_extract_ambiguous_factor(cur, m)
            if fac is not None:
                ambig_split = True

    return {
        "mean_norm_frac": statistics.mean(norm_fracs),
        "tiny_frac": tiny_hits / walk_steps,
        "l1_proxy": l1_proxy,
        "ambig_split": ambig_split,
    }


def class_group_non_smooth_probe(
    bits_list: tuple[int, ...] = (48, 64, 80, 96),
    n_seeds: int = 8,
    walk_steps: int = 48,
    seed_base: int = 9301,
) -> dict[str, Any]:
    """Test whether local class-group walks distinguish RSA semiprimes N=pq from random primes P."""
    rng = random.Random(seed_base)
    # Positive control: 24-bit semiprimes where short class group walks hit order-2 ambiguity cleanly
    pos_ctrl_solved = 0
    pos_ctrl_trials = 5
    for idx in range(pos_ctrl_trials):
        n24, _, _ = generate_balanced_semiprime(24, random.Random(seed_base + idx))
        res24 = class_group_factor(n24, timeout_s=2.0)
        if res24.solved and verify_factorization(n24, res24.factors):
            pos_ctrl_solved += 1

    rows: list[dict[str, Any]] = []
    max_abs_z = 0.0
    total_ambig_splits = 0

    for bits in bits_list:
        sp_norms: list[float] = []
        pr_norms: list[float] = []
        sp_tiny: list[float] = []
        pr_tiny: list[float] = []
        sp_l1: list[float] = []
        pr_l1: list[float] = []
        ambig_cnt = 0

        for s_off in range(n_seeds):
            srng = random.Random(seed_base + bits * 100 + s_off)
            n_sp, _, _ = generate_balanced_semiprime(bits, srng)
            p_pr = random_prime(bits, srng)
            st_sp = _sample_class_group_walk_stats(n_sp, walk_steps, rng)
            st_pr = _sample_class_group_walk_stats(p_pr, walk_steps, rng)
            sp_norms.append(st_sp["mean_norm_frac"])
            pr_norms.append(st_pr["mean_norm_frac"])
            sp_tiny.append(st_sp["tiny_frac"])
            pr_tiny.append(st_pr["tiny_frac"])
            sp_l1.append(st_sp["l1_proxy"])
            pr_l1.append(st_pr["l1_proxy"])
            if st_sp["ambig_split"]:
                ambig_cnt += 1

        z_norm = _welch_z(sp_norms, pr_norms)
        z_tiny = _welch_z(sp_tiny, pr_tiny)
        z_l1 = _welch_z(sp_l1, pr_l1)
        max_abs_z = max(max_abs_z, abs(z_norm), abs(z_tiny), abs(z_l1))
        total_ambig_splits += ambig_cnt

        rows.append({
            "bits": bits,
            "sp_norm_mean": round(statistics.mean(sp_norms), 4),
            "pr_norm_mean": round(statistics.mean(pr_norms), 4),
            "z_norm": round(z_norm, 3),
            "z_tiny": round(z_tiny, 3),
            "z_l1_proxy": round(z_l1, 3),
            "ambig_splits": ambig_cnt,
        })

    return {
        "n_seeds": n_seeds,
        "walk_steps": walk_steps,
        "pos_control_24b_solved": pos_ctrl_solved,
        "pos_control_24b_trials": pos_ctrl_trials,
        "max_abs_z": round(max_abs_z, 3),
        "total_ambig_splits": total_ambig_splits,
        "leak_detected": max_abs_z >= 3.5 or total_ambig_splits > 0,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 2. Elliptic Curve Torsion & Residue Probe
# ---------------------------------------------------------------------------


def _montgomery_ladder_trace(n: int, rng: random.Random, k_max: int = 64) -> tuple[list[int], int | None]:
    """Compute projective points [1]P, [2]P, ..., [k_max]P on a random Montgomery curve mod N."""
    def xdbl(X: int, Z: int, a24: int) -> tuple[int, int]:
        u = (X + Z) % n
        u = (u * u) % n
        v = (X - Z) % n
        v = (v * v) % n
        d = (u - v) % n
        return (u * v) % n, (d * (v + a24 * d)) % n

    def xadd(Xp: int, Zp: int, Xq: int, Zq: int, Xd: int, Zd: int) -> tuple[int, int]:
        u = ((Xp - Zp) * (Xq + Zq)) % n
        v = ((Xp + Zp) * (Xq - Zq)) % n
        a = (u + v) % n
        s = (u - v) % n
        return (Zd * a * a) % n, (Xd * s * s) % n

    sigma = rng.randrange(6, min(n - 1, 1 << 58))
    u = (sigma * sigma - 5) % n
    v = (4 * sigma) % n
    X1 = pow(u, 3, n)
    Z1 = pow(v, 3, n)
    a24_den = (16 * X1 * v) % n
    g0 = math.gcd(a24_den, n)
    if 1 < g0 < n:
        return [], g0
    inv_den = pow(a24_den, -1, n)
    diff_vu = (v - u) % n
    a24 = (pow(diff_vu, 3, n) * ((3 * u + v) % n) * inv_den) % n

    pts: list[tuple[int, int]] = [(X1, Z1)]
    if k_max >= 2:
        pts.append(xdbl(X1, Z1, a24))
    for k in range(2, k_max):
        Xp, Zp = pts[-1]
        X_prev, Z_prev = pts[-2]
        pts.append(xadd(Xp, Zp, X1, Z1, X_prev, Z_prev))

    # Batch Montgomery inversion of Z_1..Z_{k_max} -> affine x_k = X_k / Z_k mod N
    prefix: list[int] = [1]
    acc = 1
    for _xk, zk in pts:
        acc = (acc * zk) % n
        prefix.append(acc)
    g = math.gcd(acc, n)
    if 1 < g < n:
        return [], g
    if g == n:
        return [], None
    inv_all = pow(acc, -1, n)
    xs: list[int] = [0] * len(pts)
    for idx in range(len(pts) - 1, -1, -1):
        xk, zk = pts[idx]
        inv_z = (inv_all * prefix[idx]) % n
        inv_all = (inv_all * zk) % n
        xs[idx] = (xk * inv_z) % n
    return xs, None


def _short_weierstrass_ladder_split_control(n: int, p: int, q: int, rng: random.Random) -> bool:
    """Positive control: construct curve + CRT point with exact 5-torsion mod p only, verify 5*P splits N."""
    # Over F_p, Tate's universal 5-torsion curve: y^2 - (c-1)xy - c*y = x^3 - c*x^2
    # Convert to short Weierstrass modulo N: we can simply run affine addition on the cubic mod N!
    # E: y^2 + a1*x*y + a3*y = x^3 + a2*x^2 with a1=-1, a2=-2, a3=-2 has (0, 0) of order 5!
    # Put P_p = (0, 0) mod p, and pick random point (xq, yq) on same E mod q by choosing xq and solving y^2 + B*y = RHS?
    # Even simpler: pick random (xq, yq) mod q, adjust constant a6_q so (xq, yq) is on y^2 - xy - 2y = x^3 - 2x^2 + a6_q (mod q)!
    #Wait: setting a6_p = 0 mod p and a6_q != 0 mod q ensures E mod p has exact 5-torsion (0,0) while E mod q differs!
    a1, a2, a3 = -1, -2, -2
    xq = rng.randrange(3, min(q - 1, 1 << 30))
    yq = rng.randrange(3, min(q - 1, 1 << 30))
    a6_q = (yq * yq + a1 * xq * yq + a3 * yq - xq * xq * xq - a2 * xq * xq) % q
    if a6_q == 0:
        a6_q = 1
    inv_q_mod_p = pow(q, -1, p)
    # Combine CRT: A6 = 0 mod p, a6_q mod q; x0 = 0 mod p, xq mod q; y0 = 0 mod p, yq mod q
    def crt(rp: int, rq: int) -> int:
        t = ((rp - rq) * inv_q_mod_p) % p
        return rq + q * t

    _a6 = crt(0, a6_q)
    x0 = crt(0, xq)
    y0 = crt(0, yq)

    def add_pt(pt1: tuple[int, int], pt2: tuple[int, int]) -> tuple[tuple[int, int] | None, int | None]:
        x1, y1 = pt1
        x2, y2 = pt2
        if x1 == x2 and y1 == y2:
            den = (2 * y1 + a1 * x1 + a3) % n
            num = (3 * x1 * x1 + 2 * a2 * x1 - a1 * y1) % n
        else:
            den = (x2 - x1) % n
            num = (y2 - y1) % n
        g = math.gcd(den, n)
        if 1 < g < n:
            return None, g
        if g == n:
            return None, None
        lam = (num * pow(den, -1, n)) % n
        x3 = (lam * lam + a1 * lam - a2 - x1 - x2) % n
        nu = (y1 - lam * x1) % n
        y3 = (-(lam + a1) * x3 - nu - a3) % n
        return (x3, y3), None

    P = (x0, y0)
    P2, g = add_pt(P, P)
    if g is not None:
        return 1 < g < n and n % g == 0
    if P2 is None:
        return False
    P4, g = add_pt(P2, P2)
    if g is not None:
        return 1 < g < n and n % g == 0
    if P4 is None:
        return False
    _P5, g = add_pt(P4, P)
    return g is not None and 1 < g < n and n % g == 0


def ec_torsion_residue_probe(
    bits_list: tuple[int, ...] = (48, 64, 80, 96),
    n_seeds: int = 8,
    k_max: int = 64,
    seed_base: int = 9351,
) -> dict[str, Any]:
    """Test random Montgomery curves mod N vs matched primes via paired Welch z-tests."""
    rng = random.Random(seed_base)
    pos_ctrl_solved = 0
    for idx in range(5):
        n_pc, p_pc, q_pc = generate_balanced_semiprime(64, random.Random(seed_base + idx))
        if _short_weierstrass_ladder_split_control(n_pc, p_pc, q_pc, rng):
            pos_ctrl_solved += 1

    rows: list[dict[str, Any]] = []
    max_abs_z = 0.0
    clean_splits = 0

    for bits in bits_list:
        sp_unif: list[float] = []
        pr_unif: list[float] = []
        sp_lsb: list[float] = []
        pr_lsb: list[float] = []
        sp_ac: list[float] = []
        pr_ac: list[float] = []

        for s_off in range(n_seeds):
            srng = random.Random(seed_base + bits * 100 + s_off)
            n_sp, _, _ = generate_balanced_semiprime(bits, srng)
            p_pr = random_prime(bits, srng)

            for is_sp, mod, u_arr, l_arr, ac_arr in (
                (True, n_sp, sp_unif, sp_lsb, sp_ac),
                (False, p_pr, pr_unif, pr_lsb, pr_ac),
            ):
                xs, split_g = _montgomery_ladder_trace(
                    mod, random.Random(seed_base + bits * 1000 + s_off), k_max=k_max
                )
                if split_g is not None and is_sp:
                    clean_splits += 1
                    continue
                if len(xs) < 16:
                    continue
                u_arr.append(statistics.mean(x / float(mod) for x in xs))
                lsbs = [1.0 if (x & 1) else -1.0 for x in xs]
                l_arr.append(statistics.mean(lsbs))
                ac_arr.append(sum(lsbs[j] * lsbs[j + 1] for j in range(len(lsbs) - 1)) / (len(lsbs) - 1))

        z_unif = _welch_z(sp_unif, pr_unif)
        z_lsb = _welch_z(sp_lsb, pr_lsb)
        z_lsb_lag1 = _welch_z(sp_ac, pr_ac)
        max_abs_z = max(max_abs_z, abs(z_unif), abs(z_lsb), abs(z_lsb_lag1))

        rows.append({
            "bits": bits,
            "sp_unif_mean": round(statistics.mean(sp_unif), 4) if sp_unif else 0.5,
            "pr_unif_mean": round(statistics.mean(pr_unif), 4) if pr_unif else 0.5,
            "z_unif": round(z_unif, 3),
            "z_lsb": round(z_lsb, 3),
            "z_lsb_lag1": round(z_lsb_lag1, 3),
        })

    return {
        "n_seeds": n_seeds,
        "k_max": k_max,
        "pos_control_5torsion_solved": pos_ctrl_solved,
        "pos_control_trials": 5,
        "clean_accidental_splits": clean_splits,
        "max_abs_z": round(max_abs_z, 3),
        "leak_detected": max_abs_z >= 3.5 or clean_splits > 0,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 3. Quadratic Norm / Cornacchia 2048-bit Positive Control vs Zero-Leak Search
# ---------------------------------------------------------------------------


_QR64_MASK: int = 0
for _i64 in range(64):
    _QR64_MASK |= 1 << ((_i64 * _i64) & 63)


def _gauss_2d_reduce_norm(n: int, r: int) -> tuple[int, int]:
    """Reduce 2D lattice [[N, 0], [r, 1]] via exact integer Gauss reduction (overflow-proof at 4096b+)."""
    ux, uy = n, 0
    vx, vy = r % n, 1
    nu = ux * ux + uy * uy
    nv = vx * vx + vy * vy
    if nu < nv:
        ux, uy, vx, vy = vx, vy, ux, uy
        nu, nv = nv, nu

    while True:
        dot = ux * vx + uy * vy
        # Nearest integer to dot / nv without float conversion
        if dot >= 0:
            q = (2 * dot + nv) // (2 * nv)
        else:
            q = -((-2 * dot + nv) // (2 * nv))
        if q == 0:
            break
        rx = ux - q * vx
        ry = uy - q * vy
        nr = rx * rx + ry * ry
        if nr >= nu:
            break
        ux, uy, nu = vx, vy, nv
        vx, vy, nv = rx, ry, nr
        if nu < nv:
            ux, uy, vx, vy = vx, vy, ux, uy
            nu, nv = nv, nu

    if vx * vx + vy * vy == n:
        return abs(vx), abs(vy)
    return abs(ux), abs(uy)


def _generate_1mod4_semiprime(bits: int, rng: random.Random) -> tuple[int, int, int]:
    """Sample balanced N = p*q with exact bit-length and p ≡ q ≡ 1 (mod 4)."""
    b1 = bits // 2
    b2 = bits - b1
    while True:
        while True:
            p = rng.getrandbits(b1) | (1 << (b1 - 1)) | 1
            if (p & 3) == 1 and is_probable_prime(p):
                break
        while True:
            q = rng.getrandbits(b2) | (1 << (b2 - 1)) | 1
            if (q & 3) == 1 and q != p and is_probable_prime(q):
                break
        n = p * q
        if n.bit_length() == bits:
            return (n, p, q) if p < q else (n, q, p)


def quadratic_norm_lattice_probe(
    search_bits: tuple[int, ...] = (16, 20, 24, 28, 32, 36, 40, 44),
    n_seeds: int = 21,
    seed_base: int = 9401,
) -> dict[str, Any]:
    """Compare 2048-bit Cornacchia root-to-factor recovery vs zero-leak N = x^2 + y^2 search."""
    # Positive control on FULL 2048-bit N = p*q (p ≡ q ≡ 1 mod 4)
    ctrl_solved = 0
    ctrl_times_ms: list[float] = []
    for i in range(5):
        rng = random.Random(seed_base + 2048 + i)
        n2048, p1, q1 = _generate_1mod4_semiprime(2048, rng)
        t0 = time.perf_counter()
        rp = tonelli_shanks(p1 - 1, p1)
        rq = tonelli_shanks(q1 - 1, q1)
        inv_q = pow(q1, -1, p1)
        # Two inequivalent sqrt(-1) mod N via CRT
        r1 = rq + q1 * (((rp - rq) * inv_q) % p1)
        r2 = (q1 - rq) + q1 * (((rp - (q1 - rq)) * inv_q) % p1)
        x1, y1 = _gauss_2d_reduce_norm(n2048, r1)
        x2, y2 = _gauss_2d_reduce_norm(n2048, r2)
        if x1 * x1 + y1 * y1 == n2048 and x2 * x2 + y2 * y2 == n2048:
            g = math.gcd(abs(x1 * y2 - x2 * y1), n2048)
            if 1 < g < n2048 and n2048 % g == 0:
                ctrl_solved += 1
        ctrl_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Zero-leak search for N = x^2 + y^2 without oracle roots across 16b..44b
    ladder_rows: list[dict[str, Any]] = []
    med_steps_list: list[float] = []
    qr_mask = _QR64_MASK
    isqrt = math.isqrt
    for bits in search_bits:
        times_ms: list[float] = []
        steps_list: list[int] = []
        found_cnt = 0
        for s_off in range(n_seeds):
            rng = random.Random(seed_base + bits * 100 + s_off)
            n, p, q = _generate_1mod4_semiprime(bits, rng)
            lim = isqrt(n // 2) + 1
            t0 = time.perf_counter()
            y_parity = 0 if (n & 3) == 1 else 1
            solved_xy = False
            steps = 0
            for y in range(2 if y_parity == 0 else 1, lim, 2):
                steps += 1
                x2 = n - y * y
                if (qr_mask >> (x2 & 63)) & 1:
                    sx = isqrt(x2)
                    if sx * sx == x2:
                        found_cnt += 1
                        solved_xy = True
                        break
            if not solved_xy:
                # Fallback if multiple sums exist with odd/even swapped
                for y in range(1, lim):
                    steps += 1
                    x2 = n - y * y
                    if (qr_mask >> (x2 & 63)) & 1:
                        sx = isqrt(x2)
                        if sx * sx == x2:
                            found_cnt += 1
                            break
            times_ms.append(max(0.005, (time.perf_counter() - t0) * 1000.0))
            steps_list.append(steps)
        med_ms = statistics.median(times_ms)
        med_steps = float(statistics.median(steps_list))
        med_steps_list.append(med_steps)
        ladder_rows.append({
            "bits": bits,
            "found": found_cnt,
            "n_seeds": n_seeds,
            "median_steps": round(med_steps, 1),
            "median_ms": round(med_ms, 3),
        })

    fals = falsify_scaling_claim(search_bits, med_steps_list, name="Cornacchia Zero-Leak x^2+y^2", work_unit="steps")
    return {
        "pos_control_2048b_solved": ctrl_solved,
        "pos_control_2048b_trials": 5,
        "pos_control_2048b_med_ms": round(statistics.median(ctrl_times_ms), 2),
        "zero_leak_ladder": ladder_rows,
        "falsifier": fals,
    }


# ---------------------------------------------------------------------------
# 4. 2D Modular Root-Sieved Evolved GNFS Polynomial Selection
# ---------------------------------------------------------------------------


def _score_rotations_root_sieve(
    f_coeffs: list[int],
    m: int,
    u_max: int = 12,
    v_max: int = 48,
    p_bound: int = 59,
) -> list[tuple[float, int, int]]:
    """Build 2D NumPy root-sieve grid for F_rot(x) = F(x) + (u*x + v)*(x - m) across [-u_max..u_max] x [-v_max..v_max]."""
    nu = 2 * u_max + 1
    nv = 2 * v_max + 1
    grid = np.zeros((nu, nv), dtype=np.float32)
    u_vals = np.arange(-u_max, u_max + 1, dtype=np.int64)
    v_off_shift = v_max

    for p in _get_primes(p_bound):
        m_mod = m % p
        w_p = (p * math.log(p)) / (p * p - 1.0)
        f_mod = [c % p for c in f_coeffs]
        # Precompute F(r) mod p for r in 0..p-1
        for r in range(p):
            if r == m_mod:
                continue
            val = 0
            for c in reversed(f_mod):
                val = (val * r + c) % p
            inv_rm = pow((r - m_mod) % p, -1, p)
            c_r = (-val * inv_rm) % p
            # F_rot(r) == 0 mod p iff v == (c_r - u*r) mod p
            v_starts = (c_r - u_vals * r + v_off_shift) % p
            for u_idx in range(nu):
                grid[u_idx, int(v_starts[u_idx]) :: p] += w_p

    # Flatten top root-sieve peaks
    flat_idx = np.argpartition(grid.ravel(), -min(36, grid.size))[-36:]
    scored: list[tuple[float, int, int]] = []
    for fi in flat_idx.tolist():
        ui = fi // nv
        vi = fi % nv
        scored.append((float(grid[ui, vi]), ui - u_max, vi - v_max))
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored


def gnfs_root_sieve_evolved_poly(
    n: int,
    degree: int = 3,
    ad_pool: tuple[int, ...] = (6, 12, 24, 30, 60, 120, 210, 420, 840, 1260, 2520, 5040, 7560, 10080),
    u_max: int = 12,
    v_max: int = 48,
    b_alpha: int = 150,
) -> dict[str, Any]:
    """Select GNFS polynomial via smooth a_d + 2D modular root-sieve rotation + exact Murphy score."""
    cands: list[dict[str, Any]] = []
    for ad in ad_pool:
        if pow(ad, degree + 2) >= n:
            continue
        m_est = _integer_kth_root(n // ad, degree)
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

    # Run 2D modular root-sieve on top-4 leading-coeff bases
    for base in cands[:4]:
        m = base["m"]
        f0 = base["f"]
        peaks = _score_rotations_root_sieve(f0, m, u_max=u_max, v_max=v_max, p_bound=59)
        uv_list = [(u, v) for _, u, v in peaks[:28]]
        # Also include tight local neighborhood around origin
        for du in range(-2, 3):
            for dv in range(-4, 5):
                uv_list.append((du, dv))
        seen_uv: set[tuple[int, int]] = set()
        for u, v in uv_list:
            if (u, v) in seen_uv:
                continue
            seen_uv.add((u, v))
            f_rot = f0[:]
            while len(f_rot) < 3:
                f_rot.append(0)
            f_rot[0] -= v * m
            f_rot[1] += v - u * m
            f_rot[2] += u
            skew_r, lf_r = optimize_skewness(f_rot) if u != 0 else (base["skew"], compute_skewed_log_norm(f_rot, base["skew"]))
            lg_r = compute_skewed_log_norm(base["g"], skew_r)
            if lf_r + lg_r > best_score + 6.5:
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
        "method": "root_sieve_evolved",
        "degree_g": 1,
        "degree_f": len(best_poly["f"]) - 1,
        **best_poly,
    }


def run_evolved_gnfs_benchmark(
    bits_list: tuple[int, ...] = (64, 80, 96, 112, 128),
    n_seeds: int = 5,
    seed_base: int = 9101,
    area_target: int = 60_000,
    b_smooth: int = 8_000,
) -> dict[str, Any]:
    """Benchmark Root-Sieve Evolved GNFS against Kleinjung+Rot and Base-m + Scaling Falsifier."""
    methods_summary: dict[str, list[dict[str, Any]]] = {
        "base_m_1_3": [],
        "kleinjung_rot_1_3": [],
        "root_sieve_evolved_1_3": [],
    }

    for bits in bits_list:
        per_method: dict[str, list[dict[str, Any]]] = {k: [] for k in methods_summary}
        for s_off in range(n_seeds):
            seed = seed_base + bits * 100 + s_off
            rng = random.Random(seed)
            n, _, _ = generate_balanced_semiprime(bits, rng)
            pb = gnfs_base_m_poly(n, degree=3)
            pk = gnfs_kleinjung_rotated_poly(n, degree=3, rot_u_range=4, rot_v_range=8)
            pe = gnfs_root_sieve_evolved_poly(n, degree=3)

            for po in (pb, pk, pe):
                assert eval_poly(po["f"], po["m"]) == n
                res = exact_poly_resultant(po["g"], po["f"])
                assert abs(res) == n

            sb = sieve_poly_pair_smoothness(pb["g"], pb["f"], skew=1.0, area_target=area_target, b_smooth=b_smooth)
            sk = sieve_poly_pair_smoothness(pk["g"], pk["f"], skew=min(64.0, pk["skew"]), area_target=area_target, b_smooth=b_smooth)
            se = sieve_poly_pair_smoothness(pe["g"], pe["f"], skew=min(64.0, pe["skew"]), area_target=area_target, b_smooth=b_smooth)

            per_method["base_m_1_3"].append({**sb, "alpha": pb["alpha"], "score": pb["score"]})
            per_method["kleinjung_rot_1_3"].append({**sk, "alpha": pk["alpha"], "score": pk["score"]})
            per_method["root_sieve_evolved_1_3"].append({**se, "alpha": pe["alpha"], "score": pe["score"]})

        for mkey, recs in per_method.items():
            med_js = statistics.median(r["joint_smooth"] for r in recs)
            med_jr = statistics.median(r["joint_smooth_rate"] for r in recs)
            med_fr = statistics.median(r["f_smooth_rate"] for r in recs)
            med_al = statistics.median(r["alpha"] for r in recs)
            methods_summary[mkey].append({
                "bits": bits,
                "med_joint_smooth_cnt": med_js,
                "med_joint_smooth_rate": round(med_jr, 7),
                "med_f_smooth_rate": round(med_fr, 7),
                "med_alpha": round(med_al, 3),
                "med_pairs_per_joint_smooth": round(1.0 / med_jr, 2) if med_jr > 0 else None,
            })

    falsifiers: dict[str, Any] = {}
    for mkey, rows in methods_summary.items():
        bj = [r["bits"] for r in rows if r["med_pairs_per_joint_smooth"] is not None]
        wj = [r["med_pairs_per_joint_smooth"] for r in rows if r["med_pairs_per_joint_smooth"] is not None]
        falsifiers[mkey] = falsify_scaling_claim(bj, wj, name=mkey, work_unit="pairs")

    # 256-bit polynomial-quality probe
    probe_256b: dict[str, Any] = {}
    rec256: dict[str, list[dict[str, float]]] = {"base_m_1_3": [], "kleinjung_rot_1_3": [], "root_sieve_evolved_1_3": []}
    for s_off in range(3):
        n256, _, _ = generate_balanced_semiprime(256, random.Random(seed_base + 25600 + s_off))
        for k256, po in (
            ("base_m_1_3", gnfs_base_m_poly(n256, degree=3)),
            ("kleinjung_rot_1_3", gnfs_kleinjung_rotated_poly(n256, degree=3, rot_u_range=4, rot_v_range=8)),
            ("root_sieve_evolved_1_3", gnfs_root_sieve_evolved_poly(n256, degree=3)),
        ):
            rec256[k256].append({"alpha": po["alpha"], "score": po["score"]})
    for k256, rs in rec256.items():
        probe_256b[k256] = {
            "med_alpha": round(statistics.median(r["alpha"] for r in rs), 3),
            "med_score": round(statistics.median(r["score"] for r in rs), 2),
        }

    return {
        "n_seeds": n_seeds,
        "area_target": area_target,
        "b_smooth": b_smooth,
        "methods": methods_summary,
        "falsifiers": falsifiers,
        "probe_256b": probe_256b,
    }
