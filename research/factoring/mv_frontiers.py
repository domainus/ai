"""Open RSA cryptanalysis frontiers powered by multivariate mixed-modulus Coppersmith polytopes."""

from __future__ import annotations

import math
import random
import time
from typing import Any

from research.factoring.coppersmith import find_small_integer_roots
from research.factoring.math_utils import (
    _SMALL_PRIMES,
    _SMALL_PRIMES_PROD,
    exact_perfect_power,
    is_probable_prime,
    random_prime,
    verify_factorization,
)
from research.factoring.mv_polytope import (
    ShiftCandidate,
    extract_bivar_root_c99,
    extract_trivar_roots_c99,
    find_max_delta_mv_lp,
    int_pow_frac,
    poly_mul_mv,
    poly_pow_mv,
    prepare_and_reduce_basis,
    solve_mv_polytope_lp,
    solve_mv_polytope_lp_unaggregated_naive,
)


def _continued_fraction_convergents(num: int, den: int) -> list[tuple[int, int]]:
    """Return convergents (p_i, q_i) of rational num / den."""
    convs: list[tuple[int, int]] = []
    a0 = num // den
    r0 = num % den
    p_prev, p_cur = 1, a0
    q_prev, q_cur = 0, 1
    convs.append((p_cur, q_cur))
    a, b = den, r0
    while b != 0:
        ai = a // b
        a, b = b, a % b
        p_prev, p_cur = p_cur, ai * p_cur + p_prev
        q_prev, q_cur = q_cur, ai * q_cur + q_prev
        convs.append((p_cur, q_cur))
    return convs


def factor_rsa_from_d(n: int, e: int, d: int) -> dict[int, int] | None:
    """Factor balanced RSA modulus `n = p*q` from exponent `d` via e*d - 1 = k*lambda(n)."""
    if d <= 0:
        return None
    k = e * d - 1
    if k <= 0:
        return None
    s = (k & -k).bit_length() - 1
    t = k >> s
    for base in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if base >= n:
            continue
        x = pow(base, t, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s):
            y = pow(x, 2, n)
            if y == 1:
                p = math.gcd(x - 1, n)
                if 1 < p < n:
                    q = n // p
                    factors = {p: 1, q: 1} if p != q else {p: 2}
                    if verify_factorization(n, factors):
                        return factors
                break
            x = y
    return None


def _extract_mp_factors(n: int, g: int, r: int) -> dict[int, int] | None:
    """Extract and verify `{p: r, q: 1}` from a nontrivial divisor `1 < g < n` of `n = p^r q`."""
    if not (1 < g < n and n % g == 0):
        return None
    cands = [g]
    other = n // g
    cands.append(other)
    g2 = math.gcd(g, other)
    if 1 < g2 < n:
        cands.append(g2)
    expanded: list[int] = []
    for c in cands:
        expanded.append(c)
        pp = exact_perfect_power(c)
        if pp is not None:
            expanded.append(pp[0])
    for p_cand in expanded:
        pr = pow(p_cand, r)
        if p_cand > 1 and n % pr == 0:
            q_cand = n // pr
            if q_cand > 1 and q_cand != p_cand:
                factors = {p_cand: r, q_cand: 1}
                if verify_factorization(n, factors):
                    return factors
    return None


# ---------------------------------------------------------------------------
# Frontier A: Multi-Power RSA (N = p^r q, r >= 2)
# ---------------------------------------------------------------------------


def generate_multipower_rsa(
    bits: int = 512,
    r: int = 2,
    delta: float = 0.224,
    alpha_p: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a Multi-Power RSA instance `N = p^r * q` with `d ~ N^delta`."""
    rng = random.Random(seed)
    a_p = (1.0 / (r + 1)) if alpha_p is None else float(alpha_p)
    p_bits = max(16, int(round(bits * a_p)))
    q_bits = max(16, bits - r * p_bits)
    while True:
        p = random_prime(p_bits, rng)
        q = random_prime(q_bits, rng)
        if p == q:
            continue
        n = pow(p, r) * q
        phi = pow(p, r - 1) * (p - 1) * (q - 1)
        d_bits = max(8, int(round(n.bit_length() * delta)))
        top_mask = 1 << (d_bits - 1)
        for _ in range(32):
            d = rng.getrandbits(d_bits) | top_mask | 1
            if math.gcd(d, phi) == 1 and math.gcd(d, n) == 1:
                e = pow(d, -1, phi)
                if math.gcd(e, n) == 1:
                    k = (e * d - 1) // phi
                    u = k * pow(p, r - 1) * (p + q - 1)
                    return {
                        "n": n,
                        "e": e,
                        "d": d,
                        "p": p,
                        "q": q,
                        "r": r,
                        "k": k,
                        "u": u,
                        "n_bits": n.bit_length(),
                        "alpha_p_actual": math.log2(p) / n.bit_length(),
                        "delta_actual": math.log2(d) / n.bit_length(),
                    }


def multipower_mixed_lp_bound(
    r: int,
    tp: int,
    tq: int,
    alpha_p: float | None = None,
) -> dict[str, Any]:
    """Solve the mixed-(p, q) Coppersmith LP for `N = p^r q` under `W = p^tp * q^tq`."""
    a_p = (1.0 / (r + 1)) if alpha_p is None else float(alpha_p)
    a_q = 1.0 - r * a_p
    u_offset = (r - 1) * a_p + max(a_p, a_q)
    log_w = tp * a_p + tq * a_q

    a_max = int(math.ceil(tp / max(1, r - 1))) + 8
    b_max = tq + 8
    nodes = [(a, b) for a in range(a_max + 1) for b in range(b_max + 1)]
    shifts: list[ShiftCandidate] = []
    for a, b in nodes:
        cn = max(0, tq - b, math.ceil((tp - (r - 1) * a - r * b) / r))
        deps: list[tuple[int, int]] = []
        if a > 0:
            deps.append((a - 1, b))
        if b > 0:
            deps.append((a, b - 1))
            deps.append((a + 1, b - 1))
        shifts.append(
            ShiftCandidate(
                lead=(a, b),
                support=tuple(deps),
                fixed_cost=b * u_offset + float(cn),
                delta_coeff=float(a + b),
                meta=cn,
            )
        )

    lp = find_max_delta_mv_lp(nodes, shifts, log_w, lo=0.0, hi=0.80, iters=28)
    active = sorted(lp["active_nodes"], key=lambda v: (v[0] + v[1], v[1]))
    may_1var = r * (r - 1) * (a_p ** 2)
    wiener = max(0.0, 0.5 * (1.0 - u_offset))
    boneh_durfee = max(0.0, 1.0 - math.sqrt(u_offset))
    return {
        "r": r,
        "tp": tp,
        "tq": tq,
        "alpha_p": a_p,
        "alpha_q": a_q,
        "u_offset": u_offset,
        "delta_max": lp["delta_max"],
        "dim": lp["dim"],
        "active_monoms": active,
        "shift_meta": [(a, b, max(0, tq - b, math.ceil((tp - (r - 1) * a - r * b) / r))) for a, b in active],
        "may_1var_asymptotic": may_1var,
        "wiener_asymptotic": wiener,
        "bd_asymptotic": boneh_durfee,
    }


def multipower_wiener_factor(n: int, e: int, r: int = 2) -> dict[str, Any]:
    """Continued-fraction Wiener baseline on Multi-Power RSA `N = p^r q`."""
    t0 = time.perf_counter()
    for _, d_cand in _continued_fraction_convergents(e, n):
        if d_cand <= 1:
            continue
        if d_cand > int_pow_frac(n, 0.5):
            break
        g = math.gcd(e * d_cand - 1, n)
        factors = _extract_mp_factors(n, g, r)
        if factors is not None:
            return {"solved": True, "factors": factors, "d": d_cand, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
    return {"solved": False, "factors": None, "d": None, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def multipower_may_1var_factor(
    n: int,
    e: int,
    r: int = 2,
    delta_target: float = 0.21,
    tp: int = 12,
    alpha_p: float | None = None,
) -> dict[str, Any]:
    """May (2004) / LZPL (2015) pure 1-var mod-`p^{tp}` baseline (`tq = 0`)."""
    t0 = time.perf_counter()
    g_e = math.gcd(e, n)
    if 1 < g_e < n:
        fac = _extract_mp_factors(n, g_e, r)
        if fac is not None:
            return {"solved": True, "factors": fac, "dim": 0, "lll_ms": 0.0, "roots_ms": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    lp = multipower_mixed_lp_bound(r, tp, 0, alpha_p)
    active_a = sorted(a for a, _ in lp["active_monoms"])
    dim = len(active_a)
    if dim < 2:
        return {"solved": False, "factors": None, "dim": dim, "lll_ms": 0.0, "roots_ms": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    d0 = pow(e, -1, n)
    x_max = int_pow_frac(n, delta_target + 0.002)
    d_mid = x_max // 2
    x_half = d_mid + 2
    g1 = {(1,): 1, (0,): (d_mid - d0) % n}
    g1_pows = [poly_pow_mv(g1, a, 1) for a in range(max(active_a) + 1)]
    col_idx = {a: i for i, a in enumerate(active_a)}
    basis = []
    for a in active_a:
        cn = max(0, math.ceil((tp - (r - 1) * a) / r))
        scale_n = pow(n, cn)
        row = [0] * dim
        for (deg,), coeff in g1_pows[a].items():
            row[col_idx[deg]] = coeff * scale_n * pow(x_half, deg)
        basis.append(row)

    red_res = prepare_and_reduce_basis(basis, delta=0.99)
    t_r0 = time.perf_counter()
    for rvec in red_res["reduced"][:2]:
        coeffs = [rvec[j] // pow(x_half, a) for j, a in enumerate(active_a)]
        roots = find_small_integer_roots(coeffs, x_half)
        for cand in roots:
            for sgn in (1, -1):
                d_cand = d_mid + sgn * cand
                if d_cand > 0:
                    fac = _extract_mp_factors(n, math.gcd(e * d_cand - 1, n), r)
                    if fac is not None:
                        return {
                            "solved": True,
                            "factors": fac,
                            "d": d_cand,
                            "dim": dim,
                            "lp_delta_max": lp["delta_max"],
                            "lll_ms": red_res["lll_ms"],
                            "roots_ms": (time.perf_counter() - t_r0) * 1000.0,
                            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                        }
    return {
        "solved": False,
        "factors": None,
        "d": None,
        "dim": dim,
        "lp_delta_max": lp["delta_max"],
        "lll_ms": red_res["lll_ms"],
        "roots_ms": (time.perf_counter() - t_r0) * 1000.0,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def multipower_mixed_pq_factor(
    n: int,
    e: int,
    r: int = 2,
    delta_target: float = 0.224,
    tp: int = 14,
    tq: int = 5,
    alpha_p: float | None = None,
    use_bkz: bool = False,
    beta: int = 12,
) -> dict[str, Any]:
    """Factor Multi-Power RSA `N = p^r q` using LP-discovered mixed-(p, q) centered polytope."""
    t0 = time.perf_counter()
    g_e = math.gcd(e, n)
    if 1 < g_e < n:
        fac = _extract_mp_factors(n, g_e, r)
        if fac is not None:
            return {"solved": True, "factors": fac, "dim": 0, "lll_ms": 0.0, "res_ms": 0.0, "roots_ms": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    lp = multipower_mixed_lp_bound(r, tp, tq, alpha_p)
    active = lp["active_monoms"]
    dim = len(active)
    d0 = pow(e, -1, n)

    x_max = int_pow_frac(n, delta_target + 0.002)
    d_mid = x_max // 2
    x_half = d_mid + 2
    c_u = 255 if (r == 2 and alpha_p is None) else 310
    n_uoff = int_pow_frac(n, lp["u_offset"])
    u_max = max(4, (c_u * e * x_max * n_uoff) // (100 * n))
    u_mid = u_max // 2
    u_half = u_mid + 2

    g1 = {(1, 0): 1, (0, 0): (d_mid - d0) % n}
    g2 = {(0, 1): 1, (1, 0): e, (0, 0): (u_mid + e * d_mid - 1) % n}
    g1_pows = [poly_pow_mv(g1, a, 2) for a in range(max(a for a, _ in active) + 1)]
    g2_pows = [poly_pow_mv(g2, b, 2) for b in range(max(b for _, b in active) + 1)]
    col_idx = {v: i for i, v in enumerate(active)}
    x_pows = [pow(x_half, a) for a in range(max(a for a, _ in active) + 1)]
    u_pows = [pow(u_half, b) for b in range(max(b for _, b in active) + 1)]

    basis = []
    for a, b in active:
        cn = max(0, tq - b, math.ceil((tp - (r - 1) * a - r * b) / r))
        scale_n = pow(n, cn)
        poly = poly_mul_mv(g1_pows[a], g2_pows[b])
        row = [0] * dim
        for (ca, cb), coeff in poly.items():
            row[col_idx[(ca, cb)]] = coeff * scale_n * x_pows[ca] * u_pows[cb]
        basis.append(row)

    red_res = prepare_and_reduce_basis(basis, delta=0.99, use_bkz=use_bkz, beta=beta)

    def _validate(cand_xt: int) -> dict[str, Any] | None:
        for sgn in (1, -1):
            d_cand = d_mid + sgn * cand_xt
            if d_cand > 0:
                fac = _extract_mp_factors(n, math.gcd(e * d_cand - 1, n), r)
                if fac is not None:
                    return {"d": d_cand, "factors": fac}
        return None

    ext = extract_bivar_root_c99(red_res["reduced"], active, x_half, u_half, x_half, _validate, max_polys=8)
    ver = ext["verified"]
    return {
        "solved": bool(ext["found"]),
        "factors": ver["factors"] if ver else None,
        "d": ver["d"] if ver else None,
        "dim": dim,
        "lp_delta_max": lp["delta_max"],
        "prereduce_ms": red_res["prereduce_ms"],
        "lll_ms": red_res["lll_ms"],
        "res_ms": ext["res_ms"],
        "roots_ms": ext["roots_ms"],
        "res_deg": ext["res_deg"],
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def multipower_3d_pke_lp_bound(tp: int, tq: int, beta: float) -> dict[str, Any]:
    """3-variable `(x, u, z)` LP for `N = p^2 q` with top `beta` fraction of `p` leaked."""
    a_p = 1.0 / 3.0
    a_q = 1.0 / 3.0
    u_offset = 2.0 / 3.0
    z_exp = max(0.0, (1.0 - float(beta)) / 3.0)
    log_w = tp * a_p + tq * a_q

    nodes = [
        (a, b, c)
        for a in range(tp + 3)
        for b in range(tq + 4)
        for c in range(tp + 3)
        if a + b + c <= tp + 2 and a + 2 * b + c <= tp + 4
    ]
    shifts: list[ShiftCandidate] = []
    for a, b, c in nodes:
        cn = max(0, tq - b, math.ceil((tp - a - 2 * b - c) / 2))
        deps: list[tuple[int, int, int]] = []
        if a > 0:
            deps.append((a - 1, b, c))
        if b > 0:
            deps.append((a, b - 1, c))
            deps.append((a + 1, b - 1, c))
        if c > 0:
            deps.append((a, b, c - 1))
        shifts.append(
            ShiftCandidate(
                lead=(a, b, c),
                support=tuple(deps),
                fixed_cost=b * u_offset + c * z_exp + float(cn),
                delta_coeff=float(a + b),
                meta=cn,
            )
        )
    lp = find_max_delta_mv_lp(nodes, shifts, log_w, lo=0.0, hi=0.75, iters=26)
    active = sorted(lp["active_nodes"], key=lambda v: (v[0] + v[1] + v[2], v[1], v[2]))
    return {
        "tp": tp,
        "tq": tq,
        "beta": beta,
        "z_exp": z_exp,
        "delta_max": lp["delta_max"],
        "dim": lp["dim"],
        "active_monoms": active,
    }


def make_centered_p_approx(p: int, beta: float) -> tuple[int, int]:
    """Simulate top-`beta` MSB leakage of `p`, returning centered `(p_approx, z_half)`."""
    p_bits = p.bit_length()
    low_bits = max(2, int(round(p_bits * (1.0 - float(beta)))))
    mid_offset = 1 << (low_bits - 1)
    p_approx = ((p >> low_bits) << low_bits) + mid_offset
    return p_approx, mid_offset + 2


def multipower_3d_pke_factor(
    n: int,
    e: int,
    p_approx: int,
    z_half: int,
    beta: float,
    delta_target: float,
    tp: int = 8,
    tq: int = 0,
) -> dict[str, Any]:
    """Factor `N = p^2 q` inside the Double-Impossible Zone (`beta < 1/3`, `delta > 2/9`)."""
    t0 = time.perf_counter()
    lp = multipower_3d_pke_lp_bound(tp, tq, beta)
    active = lp["active_monoms"]
    dim = len(active)
    d0 = pow(e, -1, n)

    x_max = int_pow_frac(n, delta_target + 0.002)
    d_mid = x_max // 2
    x_half = d_mid + 2
    n_uoff = int_pow_frac(n, 2.0 / 3.0)
    u_max = max(4, (255 * e * x_max * n_uoff) // (100 * n))
    u_mid = u_max // 2
    u_half = u_mid + 2

    def _val_x(cand_xt: int) -> dict[str, Any] | None:
        for sgn in (1, -1):
            d_cand = d_mid + sgn * cand_xt
            if d_cand > 0:
                fac = _extract_mp_factors(n, math.gcd(e * d_cand - 1, n), 2)
                if fac is not None:
                    return {"d": d_cand, "factors": fac}
        return None

    def _val_z(cand_z: int) -> dict[str, Any] | None:
        for sgn in (1, -1):
            p_cand = p_approx + sgn * cand_z
            if 1 < p_cand < n and n % p_cand == 0:
                fac = _extract_mp_factors(n, p_cand, 2)
                if fac is not None:
                    return {"p": p_cand, "factors": fac}
        return None

    g1 = {(1, 0, 0): 1, (0, 0, 0): (d_mid - d0) % n}
    g2 = {(0, 1, 0): 1, (1, 0, 0): e, (0, 0, 0): (u_mid + e * d_mid - 1) % n}
    g3 = {(0, 0, 1): 1, (0, 0, 0): p_approx}

    g1_pows = [poly_pow_mv(g1, a, 3) for a in range(max((a for a, _, _ in active), default=0) + 1)]
    g2_pows = [poly_pow_mv(g2, b, 3) for b in range(max((b for _, b, _ in active), default=0) + 1)]
    g3_pows = [poly_pow_mv(g3, c, 3) for c in range(max((c for _, _, c in active), default=0) + 1)]
    col_idx = {v: i for i, v in enumerate(active)}
    xp = [pow(x_half, a) for a in range(len(g1_pows))]
    up = [pow(u_half, b) for b in range(len(g2_pows))]
    zp = [pow(z_half, c) for c in range(len(g3_pows))]

    basis = []
    for a, b, c in active:
        cn = max(0, tq - b, math.ceil((tp - a - 2 * b - c) / 2))
        scale_n = pow(n, cn)
        poly = poly_mul_mv(poly_mul_mv(g1_pows[a], g2_pows[b]), g3_pows[c])
        row = [0] * dim
        for (ca, cb, cc), coeff in poly.items():
            row[col_idx[(ca, cb, cc)]] = coeff * scale_n * xp[ca] * up[cb] * zp[cc]
        basis.append(row)

    red_res = prepare_and_reduce_basis(basis, delta=0.99)
    if tq == 0 and all(b == 0 for (_, b, _) in active):
        xz_active = [(a, c) for (a, _, c) in active]
        ext = extract_bivar_root_c99(red_res["reduced"], xz_active, x_half, z_half, x_half, _val_x, max_polys=8)
    else:
        ext = extract_trivar_roots_c99(
            red_res["reduced"], active, (x_half, u_half, z_half), x_half, z_half, _val_x, _val_z, max_polys=8
        )
    ver = ext["verified"]
    return {
        "solved": bool(ext["found"]),
        "factors": ver["factors"] if ver else None,
        "dim": dim,
        "lp_delta_max": lp["delta_max"],
        "lll_ms": red_res["lll_ms"],
        "res_ms": ext["res_ms"],
        "roots_ms": ext["roots_ms"],
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Frontier B: Common-Prime RSA (p = 2ga + 1, q = 2gb + 1)
# ---------------------------------------------------------------------------


def generate_common_prime_rsa(
    bits: int = 512,
    gamma: float = 0.30,
    delta: float = 0.145,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate Common-Prime RSA key `N = pq` with `p - 1 = 2ga`, `q - 1 = 2gb`, `2g ~ N^gamma`."""
    rng = random.Random(seed)
    g_bits = max(12, int(round(bits * gamma)) - 1)
    ab_bits = max(12, (bits // 2) - g_bits - 1)
    top_ab = 1 << (ab_bits - 1)
    while True:
        g = random_prime(g_bits, rng)
        big_g = 2 * g
        a = p = None
        for _ in range(8000):
            cand_a = rng.getrandbits(ab_bits) | top_ab | 1
            if is_probable_prime(big_g * cand_a + 1):
                a = cand_a
                p = big_g * cand_a + 1
                break
        if p is None or a is None:
            continue
        b = q = None
        for _ in range(8000):
            cand_b = rng.getrandbits(ab_bits) | top_ab | 1
            if cand_b != a and math.gcd(a, cand_b) == 1 and is_probable_prime(big_g * cand_b + 1):
                b = cand_b
                q = big_g * cand_b + 1
                break
        if q is None or b is None:
            continue
        n = p * q
        lam = big_g * a * b
        d_bits = max(8, int(round(n.bit_length() * delta)))
        top_d = 1 << (d_bits - 1)
        for _ in range(64):
            d = rng.getrandbits(d_bits) | top_d | 1
            if math.gcd(d, lam) == 1:
                e = pow(d, -1, lam)
                if math.gcd(e, n - 1) == 1:
                    k = (e * d - 1) // lam
                    v = k * (a + b)
                    return {
                        "n": n,
                        "e": e,
                        "d": d,
                        "p": p,
                        "q": q,
                        "g": g,
                        "big_g": big_g,
                        "a": a,
                        "b": b,
                        "k": k,
                        "v": v,
                        "n_bits": n.bit_length(),
                        "gamma_actual": math.log2(big_g) / n.bit_length(),
                        "delta_actual": math.log2(d) / n.bit_length(),
                    }


def common_prime_mixed_gm_lp_bound(
    gamma: float,
    tg: int,
    tm: int,
    e_exp: float | None = None,
) -> dict[str, Any]:
    """Solve mixed-(G, M) Coppersmith LP on Common-Prime RSA (`N - 1 = G * M`)."""
    e_val = (1.0 - float(gamma)) if e_exp is None else float(e_exp)
    v_offset = max(0.0, e_val - 0.5)
    log_w = tg * float(gamma) + tm * (1.0 - float(gamma))

    nodes = [(a, b) for a in range(tg + 8) for b in range(tm + 8)]
    shifts: list[ShiftCandidate] = []
    for a, b in nodes:
        cn = max(0, tg - a, tm - b)
        deps: list[tuple[int, int]] = []
        if a > 0:
            deps.append((a - 1, b))
        if b > 0:
            deps.append((a, b - 1))
            deps.append((a + 1, b - 1))
        shifts.append(
            ShiftCandidate(
                lead=(a, b),
                support=tuple(deps),
                fixed_cost=b * v_offset + float(cn),
                delta_coeff=float(a + b),
                meta=cn,
            )
        )
    lp = find_max_delta_mv_lp(nodes, shifts, log_w, lo=0.0, hi=0.80, iters=28)
    active = sorted(lp["active_nodes"], key=lambda v: (v[0] + v[1], v[1]))
    return {
        "gamma": gamma,
        "tg": tg,
        "tm": tm,
        "v_offset": v_offset,
        "delta_max": lp["delta_max"],
        "dim": lp["dim"],
        "active_monoms": active,
        "shift_meta": [(a, b, max(0, tg - a, tm - b)) for a, b in active],
        "wiener_asymptotic": max(0.0, 0.25 - 0.5 * gamma),
        "modg_1var_asymptotic": float(gamma) ** 2,
    }


def common_prime_3d_unravelled_lp_bound(gamma: float, m: int = 5) -> dict[str, Any]:
    """2-sheet 3D unravelled LP for Common-Prime RSA `(N-1)*x - x*y + z === 0 (mod e)`."""
    e_exp = 1.0 - float(gamma)
    nodes: list[tuple[int, int, int, int]] = []
    for a in range(m + 2):
        for b in range(m + 2):
            for d_deg in range(m + 2):
                if a + b + d_deg <= m + 2:
                    nodes.append((a, b, 0, d_deg))
        for c in range(1, m + 2):
            for d_deg in range(m + 2):
                if a + c + d_deg <= m + 2:
                    nodes.append((a, 0, c, d_deg))

    shifts: list[ShiftCandidate] = []
    for a, b, c, d_deg in nodes:
        deps: list[tuple[int, int, int, int]] = []
        if a > 0:
            if c == 0:
                deps = [(a - 1, b + 1, 0, d_deg)]
            else:
                deps = [(a, 0, c - 1, d_deg), (a - 1, 0, c - 1, d_deg + 1)]
        shifts.append(
            ShiftCandidate(
                lead=(a, b, c, d_deg),
                support=tuple(deps),
                fixed_cost=a * 0.5 + c * 0.5 + d_deg * float(gamma) + max(0, m - a) * e_exp,
                delta_coeff=float(a + b),
            )
        )
    lp = find_max_delta_mv_lp(nodes, shifts, m * e_exp, lo=0.0, hi=0.50, iters=28)
    return {"gamma": gamma, "m": m, "delta_max": lp["delta_max"], "dim": lp["dim"]}


def common_prime_wiener_factor(n: int, e: int) -> dict[str, Any]:
    """Hinek (2006) continued-fraction Wiener attack on Common-Prime RSA via `e / (N - 1)`."""
    t0 = time.perf_counter()
    for _, q_conv in _continued_fraction_convergents(e, n - 1):
        if q_conv <= 1:
            continue
        if q_conv > int_pow_frac(n, 0.5):
            break
        cands = [q_conv]
        g_div = math.gcd(q_conv, n - 1)
        if g_div > 1:
            cands.append(q_conv // g_div)
        for d_cand in cands:
            fac = factor_rsa_from_d(n, e, d_cand)
            if fac is not None:
                return {"solved": True, "factors": fac, "d": d_cand, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
    return {"solved": False, "factors": None, "d": None, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def common_prime_modg_1var_factor(
    n: int,
    e: int,
    gamma: float,
    delta_target: float,
    tg: int = 8,
) -> dict[str, Any]:
    """Univariate Coppersmith baseline mod `G^tg` (`delta < gamma^2`)."""
    t0 = time.perf_counter()
    k_mod = (n - 1) // math.gcd(e, n - 1)
    lp = common_prime_mixed_gm_lp_bound(gamma, tg, 0)
    active_a = sorted(a for a, _ in lp["active_monoms"])
    dim = len(active_a)
    if dim < 2:
        return {"solved": False, "factors": None, "dim": dim, "lll_ms": 0.0, "roots_ms": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    d0 = pow(e, -1, k_mod)
    x_max = int_pow_frac(n, delta_target + 0.002)
    d_mid = x_max // 2
    x_half = d_mid + 2
    g1 = {(1,): 1, (0,): (d_mid - d0) % k_mod}
    g1_pows = [poly_pow_mv(g1, a, 1) for a in range(max(active_a) + 1)]
    col_idx = {a: i for i, a in enumerate(active_a)}
    basis = []
    for a in active_a:
        cn = max(0, tg - a)
        scale_k = pow(k_mod, cn)
        row = [0] * dim
        for (deg,), coeff in g1_pows[a].items():
            row[col_idx[deg]] = coeff * scale_k * pow(x_half, deg)
        basis.append(row)

    red_res = prepare_and_reduce_basis(basis, delta=0.99)
    t_r0 = time.perf_counter()
    for rvec in red_res["reduced"][:2]:
        coeffs = [rvec[j] // pow(x_half, a) for j, a in enumerate(active_a)]
        roots = find_small_integer_roots(coeffs, x_half)
        for cand in roots:
            for sgn in (1, -1):
                d_cand = d_mid + sgn * cand
                if d_cand > 0:
                    fac = factor_rsa_from_d(n, e, d_cand)
                    if fac is not None:
                        return {
                            "solved": True,
                            "factors": fac,
                            "d": d_cand,
                            "dim": dim,
                            "lll_ms": red_res["lll_ms"],
                            "roots_ms": (time.perf_counter() - t_r0) * 1000.0,
                            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                        }
    return {
        "solved": False,
        "factors": None,
        "dim": dim,
        "lll_ms": red_res["lll_ms"],
        "roots_ms": (time.perf_counter() - t_r0) * 1000.0,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def common_prime_mixed_gm_factor(
    n: int,
    e: int,
    gamma: float,
    delta_target: float,
    tg: int = 4,
    tm: int = 4,
    use_bkz: bool = False,
    beta: int = 12,
) -> dict[str, Any]:
    """Factor Common-Prime RSA via LP-discovered mixed-(G, M) centered polytope."""
    t0 = time.perf_counter()
    k_mod = (n - 1) // math.gcd(e, n - 1)
    d0 = pow(e, -1, k_mod)
    lp = common_prime_mixed_gm_lp_bound(gamma, tg, tm)
    active = lp["active_monoms"]
    dim = len(active)

    x_max = int_pow_frac(n, delta_target + 0.002)
    d_mid = x_max // 2
    x_half = d_mid + 2
    # Exact parameter-free upper bound: v = k*(a+b) <= (2.85 * e * X_max) / isqrt(N)
    v_max = max(4, (285 * e * x_max) // (100 * math.isqrt(n)))
    v_mid = v_max // 2
    v_half = v_mid + 2

    g1 = {(1, 0): 1, (0, 0): (d_mid - d0) % k_mod}
    g2 = {(0, 1): 1, (1, 0): e, (0, 0): (v_mid + e * d_mid - 1) % k_mod}
    g1_pows = [poly_pow_mv(g1, a, 2) for a in range(max(a for a, _ in active) + 1)]
    g2_pows = [poly_pow_mv(g2, b, 2) for b in range(max(b for _, b in active) + 1)]
    col_idx = {v: i for i, v in enumerate(active)}
    xp = [pow(x_half, a) for a in range(max(a for a, _ in active) + 1)]
    vp = [pow(v_half, b) for b in range(max(b for _, b in active) + 1)]

    basis = []
    for a, b in active:
        cn = max(0, tg - a, tm - b)
        scale_k = pow(k_mod, cn)
        poly = poly_mul_mv(g1_pows[a], g2_pows[b])
        row = [0] * dim
        for (ca, cb), coeff in poly.items():
            row[col_idx[(ca, cb)]] = coeff * scale_k * xp[ca] * vp[cb]
        basis.append(row)

    red_res = prepare_and_reduce_basis(basis, delta=0.99, use_bkz=use_bkz, beta=beta)

    def _validate(cand_xt: int) -> dict[str, Any] | None:
        for sgn in (1, -1):
            d_cand = d_mid + sgn * cand_xt
            if d_cand > 0:
                fac = factor_rsa_from_d(n, e, d_cand)
                if fac is not None:
                    return {"d": d_cand, "factors": fac}
        return None

    ext = extract_bivar_root_c99(red_res["reduced"], active, x_half, v_half, x_half, _validate, max_polys=8)
    ver = ext["verified"]
    return {
        "solved": bool(ext["found"]),
        "factors": ver["factors"] if ver else None,
        "d": ver["d"] if ver else None,
        "dim": dim,
        "lp_delta_max": lp["delta_max"],
        "prereduce_ms": red_res["prereduce_ms"],
        "lll_ms": red_res["lll_ms"],
        "res_ms": ext["res_ms"],
        "roots_ms": ext["roots_ms"],
        "res_deg": ext["res_deg"],
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Frontier C: CRT-RSA Small (d_p, d_q), PKE & LP Tightness Audit
# ---------------------------------------------------------------------------


def generate_crt_rsa(
    bits: int = 512,
    alpha: float = 0.65,
    delta: float = 0.115,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a CRT-RSA key with `e ~ N^alpha` and `d_p, d_q ~ N^delta`."""
    rng = random.Random(seed)
    dp_bits = max(8, int(round(bits * delta)))
    k_bits = max(8, int(round(bits * (alpha + delta - 0.5))))
    e_target_bits = int(round(bits * alpha))
    p_min = 1 << (bits // 2 - 2)
    p_max = 1 << (bits // 2 + 1)
    top_dp = 1 << (dp_bits - 1)
    top_k = 1 << (k_bits - 1)

    while True:
        dp = rng.getrandbits(dp_bits) | top_dp | 1
        dq = rng.getrandbits(dp_bits) | top_dp | 1
        if dp == dq or math.gcd(dp, dq) != 1:
            continue
        k = rng.getrandbits(k_bits) | top_k | 1
        l = rng.getrandbits(k_bits) | top_k | 1
        if k == l or math.gcd(k, l) != 1 or math.gcd(dp, k) != 1 or math.gcd(dq, l) != 1:
            continue
        e1 = pow(dp, -1, k)
        e2 = pow(dq, -1, l)
        step = k * l
        inv_k = pow(k, -1, l)
        t_crt = ((e2 - e1) * inv_k) % l
        e0 = e1 + k * t_crt
        e_start = ((1 << (e_target_bits - 1)) - e0) // step
        if e_start < 1:
            e_start = 1
        t = e_start + rng.randrange(1, 200)
        for _ in range(40000):
            e_cand = e0 + t * step
            t += 1
            num_p = e_cand * dp - 1
            if num_p % k != 0:
                continue
            p_cand = num_p // k + 1
            if p_cand < p_min or p_cand > p_max or (p_cand & 1) == 0:
                continue
            if math.gcd(p_cand, _SMALL_PRIMES_PROD) != 1:
                continue
            num_q = e_cand * dq - 1
            if num_q % l != 0:
                continue
            q_cand = num_q // l + 1
            if q_cand < p_min or q_cand > p_max or q_cand == p_cand or (q_cand & 1) == 0:
                continue
            if math.gcd(q_cand, _SMALL_PRIMES_PROD) != 1:
                continue
            if is_probable_prime(p_cand) and is_probable_prime(q_cand):
                n = p_cand * q_cand
                return {
                    "n": n,
                    "e": e_cand,
                    "dp": dp,
                    "dq": dq,
                    "p": p_cand,
                    "q": q_cand,
                    "k": k,
                    "l": l,
                    "n_bits": n.bit_length(),
                    "alpha_actual": math.log2(e_cand) / n.bit_length(),
                    "delta_actual": max(math.log2(dp), math.log2(dq)) / n.bit_length(),
                }


def _solve_monic_int_quadratic(s: int, p_prod: int) -> tuple[int, int] | None:
    """Solve `t^2 - s*t + p_prod = 0` over integers."""
    disc = s * s - 4 * p_prod
    if disc < 0:
        return None
    root = math.isqrt(disc)
    if root * root != disc:
        return None
    if (s + root) % 2 != 0:
        return None
    return (s + root) // 2, (s - root) // 2


def crt_rsa_bm_linear_factor(
    n: int,
    e: int,
    alpha: float,
    delta_target: float,
) -> dict[str, Any]:
    """Bleichenbacher–May (PKC 2006) 3D lattice attack on CRT-RSA `e^2 X1 + e X2 - X3 = kl*(N-1)`."""
    t0 = time.perf_counter()
    from research.factoring.native_lll import lll_gmp_c

    mod = n - 1
    w1 = int_pow_frac(n, 2.0 * delta_target + 0.002)
    w2 = int_pow_frac(n, 2.0 * delta_target + alpha - 0.5 + 0.004)
    w3 = int_pow_frac(n, delta_target + alpha - 0.5 + 0.003)

    e2_mod = (e * e) % mod
    e1_mod = e % mod
    s0 = w2 * w3
    s1 = w1 * w3
    s2 = w1 * w2
    basis = [
        [1 * s0, 0, e2_mod * s2],
        [0, 1 * s1, e1_mod * s2],
        [0, 0, mod * s2],
    ]
    t1 = time.perf_counter()
    red = lll_gmp_c(basis, delta=0.99)
    lll_ms = (time.perf_counter() - t1) * 1000.0

    def _try_vec(vec: list[int]) -> dict[str, Any] | None:
        if vec[0] % s0 != 0 or vec[1] % s1 != 0 or vec[2] % s2 != 0:
            return None
        for sgn in (1, -1):
            x1 = sgn * (vec[0] // s0)
            x2 = sgn * (vec[1] // s1)
            x3 = sgn * (vec[2] // s2)
            if x1 <= 0 or x2 <= 0 or x3 <= 0:
                continue
            lhs = e * e * x1 + e * x2 - x3
            if lhs <= 0 or lhs % mod != 0:
                continue
            kl = lhs // mod
            k_plus_l = x3 + 1
            kl_pair = _solve_monic_int_quadratic(k_plus_l, kl)
            if kl_pair is None:
                continue
            k_c, l_c = kl_pair
            if k_c <= 1 or l_c <= 1:
                continue
            ab_pair = _solve_monic_int_quadratic(x2, x1 * (k_c - 1) * (l_c - 1))
            if ab_pair is None:
                continue
            a_val, b_val = ab_pair
            for k_try, l_try in ((k_c, l_c), (l_c, k_c)):
                if a_val % (l_try - 1) == 0 and b_val % (k_try - 1) == 0:
                    dp_c = a_val // (l_try - 1)
                    dq_c = b_val // (k_try - 1)
                    if dp_c > 0 and dq_c > 0 and (e * dp_c - 1) % k_try == 0 and (e * dq_c - 1) % l_try == 0:
                        p_c = (e * dp_c - 1) // k_try + 1
                        q_c = (e * dq_c - 1) // l_try + 1
                        if p_c * q_c == n and verify_factorization(n, {p_c: 1, q_c: 1}):
                            return {"factors": {p_c: 1, q_c: 1}, "dp": dp_c, "dq": dq_c}
        return None

    for row in red:
        res = _try_vec(row)
        if res is not None:
            return {"solved": True, **res, "lll_ms": lll_ms, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
    for c0 in range(-3, 4):
        for c1 in range(-3, 4):
            comb = [c0 * red[0][i] + c1 * red[1][i] for i in range(3)]
            res = _try_vec(comb)
            if res is not None:
                return {"solved": True, **res, "lll_ms": lll_ms, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
    return {"solved": False, "factors": None, "lll_ms": lll_ms, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def crt_rsa_modp_lp_bound(alpha: float, m: int = 8) -> dict[str, Any]:
    """2-var Coppersmith LP for `e*d_p + (k - 1) === 0 (mod p)` (`p = N^0.5`)."""
    nodes = [(a, b) for a in range(m + 6) for b in range(m + 6) if a + b <= m + 6]
    idx = {v: i for i, v in enumerate(nodes)}
    # Binary search delta manually because y_exp = max(0, delta + alpha - 0.5)
    lo, hi = 0.0, 0.5
    from scipy.sparse import csc_matrix
    import numpy as np
    import scipy.optimize as opt

    rows, cols, vals, b_ub = [], [], [], []
    row = 0
    for i in range(len(nodes)):
        rows.append(row); cols.append(i); vals.append(-1.0)
    b_ub.append(-1.0); row += 1
    for i, (a, b) in enumerate(nodes):
        if b > 0:
            nb = (a + 1, b - 1)
            if nb in idx:
                rows.append(row); cols.append(i); vals.append(1.0)
                rows.append(row); cols.append(idx[nb]); vals.append(-1.0)
                b_ub.append(0.0); row += 1
            else:
                rows.append(row); cols.append(i); vals.append(1.0)
                b_ub.append(0.0); row += 1
    A_ub = csc_matrix((vals, (rows, cols)), shape=(row, len(nodes)))
    b_ub_arr = np.array(b_ub, dtype=float)

    def _feas(delta: float) -> tuple[bool, int]:
        y_exp = max(0.0, delta + float(alpha) - 0.5)
        cost = np.array([a * delta + b * y_exp + max(0, m - b) * 1.0 - 0.5 * m for a, b in nodes], dtype=float)
        res = opt.linprog(cost, A_ub=A_ub, b_ub=b_ub_arr, bounds=(0, 1), method="highs")
        if res.success and res.x is not None and res.fun < -1e-9:
            max_u = float(np.max(res.x))
            dim = sum(1 for v in res.x if v > max(1e-7, 1e-4 * max_u))
            return True, dim
        return False, 0

    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if _feas(mid)[0]:
            lo = mid
        else:
            hi = mid
    ok, dim = _feas(max(0.0, lo - 1e-4))
    return {
        "alpha": alpha,
        "m": m,
        "delta_max": float(lo),
        "dim": dim if ok else 0,
        "bm_linear": min(0.25, 0.4 * max(0.0, 1.0 - float(alpha))),
    }


def crt_rsa_3d_pke_lp_bound(alpha: float, beta_p: float, m: int = 6) -> dict[str, Any]:
    """3-var `(d_p, k-1, z_p)` LP mod `p` when top `beta_p` fraction of `p` is leaked."""
    z_exp = 0.5 * (1.0 - float(beta_p))
    nodes = [(a, b, c) for a in range(m + 3) for b in range(m + 3) for c in range(m + 3) if a + b + c <= m + 3]
    idx = {v: i for i, v in enumerate(nodes)}
    from scipy.sparse import csc_matrix
    import numpy as np
    import scipy.optimize as opt

    rows, cols, vals, b_ub = [], [], [], []
    row = 0
    for i in range(len(nodes)):
        rows.append(row); cols.append(i); vals.append(-1.0)
    b_ub.append(-1.0); row += 1
    for i, (a, b, c) in enumerate(nodes):
        deps = []
        if b > 0:
            deps.append((a + 1, b - 1, c))
        if c > 0:
            deps.append((a, b, c - 1))
        for nb in deps:
            if nb in idx:
                rows.append(row); cols.append(i); vals.append(1.0)
                rows.append(row); cols.append(idx[nb]); vals.append(-1.0)
                b_ub.append(0.0); row += 1
            else:
                rows.append(row); cols.append(i); vals.append(1.0)
                b_ub.append(0.0); row += 1
    A_ub = csc_matrix((vals, (rows, cols)), shape=(row, len(nodes)))
    b_ub_arr = np.array(b_ub, dtype=float)

    def _feas(delta: float) -> tuple[bool, int]:
        y_exp = max(0.0, delta + float(alpha) - 0.5)
        cost = np.array(
            [a * delta + b * y_exp + c * z_exp + max(0, m - b - c) * 1.0 - 0.5 * m for a, b, c in nodes],
            dtype=float,
        )
        res = opt.linprog(cost, A_ub=A_ub, b_ub=b_ub_arr, bounds=(0, 1), method="highs")
        if res.success and res.x is not None and res.fun < -1e-9:
            max_u = float(np.max(res.x))
            dim = sum(1 for v in res.x if v > max(1e-7, 1e-4 * max_u))
            return True, dim
        return False, 0

    lo, hi = 0.0, 0.5
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if _feas(mid)[0]:
            lo = mid
        else:
            hi = mid
    ok, dim = _feas(max(0.0, lo - 1e-4))
    return {"alpha": alpha, "beta_p": beta_p, "m": m, "delta_max": float(lo), "dim": dim if ok else 0}


def build_multishift_audit_fixture() -> tuple[list[tuple[int, int]], list[ShiftCandidate], float]:
    """Construct a multi-shift 2-var pool where shifts share common dependency `(0, 0)`."""
    nodes = [(0, 0), (1, 0), (2, 0), (0, 2), (2, 2)]
    log_w = 0.50
    shifts = [
        ShiftCandidate((0, 0), (), 1.05, 0.0),
        ShiftCandidate((2, 0), (), 0.50, 0.0),
        ShiftCandidate((0, 2), (), 0.50, 0.0),
        ShiftCandidate((2, 2), (), 0.50, 0.0),
        # Four shifts anchored at `(1, 0)` all sharing expensive dependency `(0, 0)` plus distinct leaves:
        ShiftCandidate((1, 0), ((0, 0), (2, 0)), 0.10, 0.5),
        ShiftCandidate((1, 0), ((0, 0), (0, 2)), 0.10, 0.5),
        ShiftCandidate((1, 0), ((0, 0), (2, 2)), 0.10, 0.5),
    ]
    return nodes, shifts, log_w


def crt_rsa_tightness_audit() -> dict[str, Any]:
    """Quantify why tight aggregated `sum w_s <= u_{dep}` prevents false fractional splits."""
    nodes, shifts, log_w = build_multishift_audit_fixture()
    probe_delta = 0.10
    naive = solve_mv_polytope_lp_unaggregated_naive(nodes, shifts, probe_delta, log_w)
    tight = solve_mv_polytope_lp(nodes, shifts, probe_delta, log_w)

    # Also evaluate multi-shift choice over full CRT-RSA equation F(dp, dq, kp, lp)
    # where `(1, 1, 0)` can shift via `g1` (dep `(2, 0)` cost) or `g2` (dep `(0, 2)` cost)
    lo_n, hi_n = 0.0, 0.5
    for _ in range(24):
        mid = 0.5 * (lo_n + hi_n)
        if solve_mv_polytope_lp_unaggregated_naive(nodes, shifts, mid, log_w)["feasible"]:
            lo_n = mid
        else:
            hi_n = mid
    tight_res = find_max_delta_mv_lp(nodes, shifts, log_w, lo=0.0, hi=0.5, iters=24)
    return {
        "probe_delta": probe_delta,
        "naive_feasible_at_probe": naive["feasible"],
        "naive_has_fractional_split": naive["has_fractional_split"],
        "tight_feasible_at_probe": tight["feasible"],
        "tight_discrete_slack_at_probe": tight["discrete_slack"],
        "naive_delta_max": float(lo_n),
        "tight_delta_max": float(tight_res["delta_max"]),
        "false_gap_eliminated": float(lo_n - tight_res["delta_max"]),
    }
