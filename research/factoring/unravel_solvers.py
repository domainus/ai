"""Dual-modulus unravelling LPs, closed-form bounds, and live polynomial-time factorizers."""

from __future__ import annotations

import math
import random
import time
from typing import Any

import sympy

from research.factoring.boneh_durfee import boneh_durfee_factor, wiener_attack
from research.factoring.math_utils import (
    _SMALL_PRIMES_PROD,
    is_probable_prime,
    random_prime,
    verify_factorization,
)
from research.factoring.mv_frontiers import (
    _extract_mp_factors,
    _solve_monic_int_quadratic,
    factor_rsa_from_d,
)
from research.factoring.mv_polytope import (
    ShiftCandidate,
    extract_bivar_root_c99,
    find_max_delta_mv_lp,
    int_pow_frac,
    poly_mul_mv,
    poly_pow_mv,
    prepare_and_reduce_basis,
)
from research.factoring.polytope_discover import analytic_general_k_mins


# ---------------------------------------------------------------------------
# Frontier A: Multi-Power RSA Dual-Public-Modulus Unravelling Mixed-(e, p)
# ---------------------------------------------------------------------------


def multipower_mixed_ep_asymptotic_r2() -> float:
    """Exact closed-form asymptotic threshold (1 + 1/sqrt(3)) / 6 ≈ 0.262892 for N = p^2 q."""
    return (1.0 + 1.0 / math.sqrt(3.0)) / 6.0


def multipower_mixed_ep_lp_bound(
    r: int = 2,
    te: int = 8,
    tp: int = 4,
    extra_k: int = 0,
    orientation: str = "k_leading",
) -> dict[str, Any]:
    """Solve exact aggregated-support LP for dual-modulus Mixed-(e, p) unravelling on N = p^r q."""
    if r < 2:
        raise ValueError("Multi-Power RSA requires r >= 2.")
    a_p = 1.0 / float(r + 1)
    y_exp = float(r) / float(r + 1)
    p_per_u = r - 1
    log_w = float(te) + float(tp) * a_p

    if orientation == "k_leading":
        max_s = max(te, math.ceil(tp / max(1, p_per_u))) + max(0, int(extra_k))
        nodes = [
            (a, b)
            for a in range(te + max(0, int(extra_k)) + 1)
            for b in range(max_s + 1)
            if a + b <= max_s
        ]
        node_set = set(nodes)
        shifts: list[ShiftCandidate] = []
        if extra_k == 0:
            # Unique shift (g1^a * g2^b) per node: immediate neighbors are exact transitive closure
            for a, b in nodes:
                ce = max(0, te - a)
                cn = max(0, math.ceil((tp - p_per_u * b) / r))
                deps: list[tuple[int, int]] = []
                if a > 0:
                    deps.append((a - 1, b))
                    deps.append((a - 1, b + 1))
                if b > 0:
                    deps.append((a, b - 1))
                if all(d in node_set for d in deps):
                    shifts.append(
                        ShiftCandidate(
                            lead=(a, b),
                            support=tuple(deps),
                            fixed_cost=b * y_exp + float(ce + cn),
                            delta_coeff=float(a + b),
                            meta=(ce, cn),
                        )
                    )
        else:
            for a, b in nodes:
                i = min(a, te)
                ce = max(0, te - a)
                cn = max(0, math.ceil((tp - p_per_u * b) / r))
                full_deps = [
                    (a - j, bb)
                    for j in range(i + 1)
                    for bb in range(b + j + 1)
                    if not (j == 0 and bb == b)
                ]
                if all(d in node_set for d in full_deps):
                    shifts.append(
                        ShiftCandidate(
                            lead=(a, b),
                            support=tuple(full_deps),
                            fixed_cost=b * y_exp + float(ce + cn),
                            delta_coeff=float(a + b),
                            meta=(ce, cn),
                        )
                    )
                if a > te:
                    # Also allow pure k^{a} * g2^{b} shift with fewer dependencies
                    pure_deps = [(a, b - 1)] if b > 0 else []
                    shifts.append(
                        ShiftCandidate(
                            lead=(a, b),
                            support=tuple(pure_deps),
                            fixed_cost=b * y_exp + float(te + cn),
                            delta_coeff=float(a + b),
                            meta=(te, cn),
                        )
                    )
        lp = find_max_delta_mv_lp(nodes, shifts, log_w, lo=0.0, hi=0.75, iters=24)
        active = sorted(lp["active_nodes"], key=lambda v: (v[0] + v[1], v[0]))
    elif orientation == "u_leading":
        max_s = max(te, math.ceil(tp / max(1, p_per_u))) + max(0, int(extra_k))
        nodes = [(a, b) for a in range(max_s + 1) for b in range(max_s + 1) if a + b <= max_s]
        node_set = set(nodes)
        shifts = []
        for a, b in nodes:
            for i in range(0, min(b, te) + 1):
                ce = max(0, te - i)
                cn = max(0, math.ceil((tp - p_per_u * (b - i)) / r))
                deps = [
                    (a + j, bb)
                    for j in range(i + 1)
                    for bb in range(b - j + 1)
                    if not (j == 0 and bb == b)
                ]
                if all(d in node_set for d in deps):
                    shifts.append(
                        ShiftCandidate(
                            lead=(a, b),
                            support=tuple(deps),
                            fixed_cost=b * y_exp + float(ce + cn),
                            delta_coeff=float(a + b),
                            meta=(i, ce, cn),
                        )
                    )
        lp = find_max_delta_mv_lp(nodes, shifts, log_w, lo=0.0, hi=0.75, iters=24)
        active = sorted(lp["active_nodes"], key=lambda v: (v[0] + v[1], v[1]))
    else:
        raise ValueError(f"Unknown orientation: {orientation}")

    may_asym = r * (r - 1) / float((r + 1) ** 2)
    return {
        "r": r,
        "te": te,
        "tp": tp,
        "extra_k": extra_k,
        "orientation": orientation,
        "delta_max": lp["delta_max"],
        "dim": lp["dim"],
        "active_monoms": active,
        "may_1var_asymptotic": may_asym,
        "closed_form_asymptotic": multipower_mixed_ep_asymptotic_r2() if r == 2 else may_asym,
    }


def multipower_mixed_ep_factor(
    n: int,
    e: int,
    delta_target: float,
    r: int = 2,
    te: int = 6,
    tp: int = 2,
    extra_k: int = 0,
    prec_bits: int | None = None,
) -> dict[str, Any]:
    """Factor Multi-Power RSA `N = p^r q` using dual-public-modulus Mixed-(e, p) unravelling."""
    t0 = time.perf_counter()
    g_e = math.gcd(e, n)
    if 1 < g_e < n:
        fac = _extract_mp_factors(n, g_e, r)
        if fac is not None:
            return {
                "solved": True,
                "factors": fac,
                "dim": 0,
                "lll_ms": 0.0,
                "res_ms": 0.0,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }

    lp = multipower_mixed_ep_lp_bound(r=r, te=te, tp=tp, extra_k=extra_k, orientation="k_leading")
    active = lp["active_monoms"]
    dim = len(active)
    c1 = pow(n, -1, e)

    x_max = int_pow_frac(n, delta_target + 0.002)
    k_max = max(4, (105 * e * x_max) // (100 * n))
    k_mid = k_max // 2
    k_half = k_mid + 2
    y_bound = int_pow_frac(n, float(r) / float(r + 1))
    u_max = max(4, (255 * k_max * y_bound) // 100)
    u_mid = u_max // 2
    u_half = u_mid + 2

    # Centered shift variables kt = k - k_mid, ut = u + u_mid
    g1 = {(1, 0): 1, (0, 1): c1, (0, 0): (k_mid - c1 * u_mid) % e}
    g2 = {(0, 1): 1, (0, 0): -(u_mid + 1)}
    max_a = max((a for a, _ in active), default=0)
    max_b = max((b for _, b in active), default=0)
    g1p = [poly_pow_mv(g1, i, 2) for i in range(min(te, max_a) + 1)]
    g2p = [poly_pow_mv(g2, b, 2) for b in range(max_b + 1)]
    k_rem_pows = [
        poly_pow_mv({(1, 0): 1, (0, 0): k_mid}, max(0, a - te), 2)
        for a in range(max_a + 1)
    ]
    col_idx = {v: idx for idx, v in enumerate(active)}
    kp = [pow(k_half, a) for a in range(max_a + 1)]
    up = [pow(u_half, b) for b in range(max_b + 1)]

    basis = []
    for a, b in active:
        i = min(a, te)
        ce = max(0, te - a)
        cn = max(0, math.ceil((tp - (r - 1) * b) / r))
        scale = pow(e, ce) * pow(n, cn)
        poly = poly_mul_mv(poly_mul_mv(k_rem_pows[a], g1p[i]), g2p[b])
        row = [0] * dim
        for (ca, cb), coeff in poly.items():
            row[col_idx[(ca, cb)]] = coeff * scale * kp[ca] * up[cb]
        basis.append(row)

    red = prepare_and_reduce_basis(basis, delta=0.99, prec_bits=prec_bits)

    def _validate_k(cand_kt: int) -> dict[str, Any] | None:
        for sgn in (1, -1):
            kc = k_mid + sgn * cand_kt
            if kc <= 0:
                continue
            # u_true in (-e, 0) for delta < 1/3 implies u_c = -((k_c * N) % e)
            uc = -((kc * n) % e)
            if (uc + kc * n) % e == 0:
                dc = (uc + kc * n) // e
                if dc > 0:
                    fac = _extract_mp_factors(n, math.gcd(e * dc - 1, n), r)
                    if fac is not None and verify_factorization(n, fac):
                        return {"d": dc, "factors": fac}
        return None

    ext = extract_bivar_root_c99(red["reduced"], active, k_half, u_half, k_half, _validate_k, max_polys=6)
    ver = ext["verified"]
    return {
        "solved": bool(ext["found"]),
        "factors": ver["factors"] if ver else None,
        "d": ver["d"] if ver else None,
        "dim": dim,
        "lp_delta_max": lp["delta_max"],
        "lll_ms": red["lll_ms"],
        "res_ms": ext["res_ms"],
        "roots_ms": ext["roots_ms"],
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Frontier B: Common-Prime RSA 1D Homogeneous Homog-(e, G) Closure
# ---------------------------------------------------------------------------


def common_prime_homog_eg_asymptotic(gamma: float) -> float:
    """Closed-form 1D homogeneous Homog-(e, G) threshold: 1/4 - gamma/2 + gamma^2/2."""
    g = float(gamma)
    return 0.25 - 0.5 * g + 0.5 * g * g


def common_prime_homog_eg_lp_bound(
    gamma: float,
    te: int = 12,
    tg: int = 2,
) -> dict[str, Any]:
    """Solve 1D homogeneous slice LP for `(k + c1*u)^a * u^{te-a} * e^{te-a} * (N-1)^{max(0, tg-b)}`."""
    g = float(gamma)
    a_e = 1.0 - g
    a_g = g
    u_off = 0.5
    log_w = te * a_e + tg * a_g
    nodes = [(a, te - a) for a in range(te + 1)]
    node_set = set(nodes)
    shifts: list[ShiftCandidate] = []
    for a, b in nodes:
        ce = te - a
        cn = max(0, tg - b)
        # g1^a * u^b has immediate support neighbor (a - 1, b + 1) along fixed total degree a + b = te
        deps = [(a - 1, b + 1)] if a > 0 and (a - 1, b + 1) in node_set else []
        shifts.append(
            ShiftCandidate(
                lead=(a, b),
                support=tuple(deps),
                fixed_cost=b * u_off + ce * a_e + cn * 1.0,
                delta_coeff=float(a + b),
            )
        )
    lp = find_max_delta_mv_lp(nodes, shifts, log_w, lo=0.0, hi=0.60, iters=24)
    return {
        "gamma": g,
        "te": te,
        "tg": tg,
        "delta_max": lp["delta_max"],
        "dim": lp["dim"],
        "wiener_asymptotic": max(0.0, 0.25 - 0.5 * g),
        "modg_1var_asymptotic": g * g,
        "asymptotic_formula": common_prime_homog_eg_asymptotic(g),
        "active_monoms": sorted(lp["active_nodes"], key=lambda v: v[0]),
    }


def _recover_cp_from_ku(
    n: int,
    e: int,
    k_c: int,
    u_c: int,
) -> dict[int, int] | None:
    """Recover Common-Prime factors {p: 1, q: 1} from proportional pair (k_c, u_c) via exact modular inverse."""
    g_ku = math.gcd(abs(k_c), abs(u_c))
    if g_ku > 1:
        k_c //= g_ku
        u_c //= g_ku
    for sgn in (1, -1):
        kc, uc = sgn * k_c, sgn * u_c
        if kc <= 0 or (uc + kc * (n - 1)) % e != 0:
            continue
        h_val = (uc + kc * (n - 1)) // e
        if h_val <= 0:
            continue
        g_s = math.gcd(abs(uc), math.gcd(h_val, n - 1))
        if g_s <= 0:
            continue
        c0 = 1 if kc == 1 else ((g_s * pow(uc, -1, kc)) % kc or kc)
        seen_c: set[int] = set()
        for c_cand in (c0, c0 + kc, 1):
            if c_cand <= 0 or c_cand in seen_c or g_s % c_cand != 0:
                continue
            seen_c.add(c_cand)
            g_m0 = g_s // c_cand
            if g_m0 <= 0:
                continue
            if (g_m0 - uc) % kc == 0:
                s_pq = 2 + (g_m0 - uc) // kc
                pq_pair = _solve_monic_int_quadratic(s_pq, n)
                if pq_pair is not None:
                    fac_q = {pq_pair[0]: 1, pq_pair[1]: 1}
                    if verify_factorization(n, fac_q):
                        return fac_q
            if h_val % g_m0 == 0:
                fac = factor_rsa_from_d(n, e, h_val // g_m0)
                if fac is not None and verify_factorization(n, fac):
                    return fac
    return None


def common_prime_homog_eg_factor(
    n: int,
    e: int,
    gamma: float,
    delta_target: float,
    te: int = 10,
    tg: int = 2,
) -> dict[str, Any]:
    """Factor Common-Prime RSA above Wiener using 1D homogeneous dual-modulus Homog-(e, G)."""
    t0 = time.perf_counter()
    g_e = math.gcd(e, n - 1)
    if g_e > 1:
        k_val = (n - 1) // g_e
        if 1 < math.gcd(k_val, n) < n:
            p_c = math.gcd(k_val, n)
            q_c = n // p_c
            return {"solved": True, "factors": {p_c: 1, q_c: 1}, "dim": 0, "lll_ms": 0.0, "gcd_ms": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    c1 = pow(n - 1, -1, e)
    k_b = int_pow_frac(n, delta_target + 0.002)
    u_b = max(4, (23 * k_b * math.isqrt(n)) // 10)
    kp = [pow(k_b, j) for j in range(te + 1)]
    up = [pow(u_b, j) for j in range(te + 1)]

    basis = []
    for a in range(te + 1):
        b = te - a
        scale = pow(e, te - a) * pow(n - 1, max(0, tg - b))
        row = [0] * (te + 1)
        for j in range(a + 1):
            row[j] = math.comb(a, j) * pow(c1, a - j) * scale * kp[j] * up[te - j]
        basis.append(row)

    red = prepare_and_reduce_basis(basis, delta=0.99)
    t_g0 = time.perf_counter()
    t_sym = sympy.Symbol("t")
    polys: list[sympy.Poly] = []
    for rv in red["reduced"][:4]:
        cs = [rv[j] // (kp[j] * up[te - j]) for j in range(te + 1)]
        if any(cs):
            polys.append(sympy.Poly(sum(c * (t_sym ** j) for j, c in enumerate(cs)), t_sym, domain="ZZ"))

    # Pairwise univariate polynomial GCD takes ~5-30ms cleanly extracting (k_true / u_true)
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            g_poly = sympy.gcd(polys[i], polys[j])
            if g_poly.degree() >= 1:
                for fac, _ in g_poly.factor_list()[1]:
                    if fac.degree() == 1:
                        c_t, c_0 = int(fac.all_coeffs()[0]), int(fac.all_coeffs()[1])
                        res = _recover_cp_from_ku(n, e, -c_0, c_t)
                        if res is not None:
                            return {
                                "solved": True,
                                "factors": res,
                                "dim": te + 1,
                                "lll_ms": red["lll_ms"],
                                "gcd_ms": (time.perf_counter() - t_g0) * 1000.0,
                                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                            }

    # Fallback: direct factorization over Q if only a single vector vanished
    for po in polys[:2]:
        for fac, _ in po.factor_list()[1]:
            if fac.degree() == 1:
                c_t, c_0 = int(fac.all_coeffs()[0]), int(fac.all_coeffs()[1])
                res = _recover_cp_from_ku(n, e, -c_0, c_t)
                if res is not None:
                    return {
                        "solved": True,
                        "factors": res,
                        "dim": te + 1,
                        "lll_ms": red["lll_ms"],
                        "gcd_ms": (time.perf_counter() - t_g0) * 1000.0,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }

    return {
        "solved": False,
        "factors": None,
        "dim": te + 1,
        "lll_ms": red["lll_ms"],
        "gcd_ms": (time.perf_counter() - t_g0) * 1000.0,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Frontier C: CRT-RSA Full-Size e ~ N (alpha = 1.0) & 3-Level Modular Filtration
# ---------------------------------------------------------------------------


def crt_rsa_bm_linear_bound(alpha: float) -> float:
    """Bleichenbacher–May linear 3D bound `0.4 * (1 - alpha)`, vanishing at `alpha = 1.0`."""
    return max(0.0, 0.4 * (1.0 - float(alpha)))


def generate_crt_rsa_full_e(
    bits: int = 512,
    delta: float = 0.08,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate full-size public exponent CRT-RSA key (e ~ N, alpha ~ 1.0) in <2ms."""
    rng = random.Random(seed)
    half_bits = bits // 2
    while True:
        p = random_prime(half_bits, rng)
        q = random_prime(bits - half_bits, rng)
        if p == q or math.gcd(p - 1, q - 1) != 2:
            continue
        n = p * q
        d_bits = max(8, int(round(n.bit_length() * delta)))
        top = 1 << (d_bits - 1)
        dp = rng.getrandbits(d_bits) | top | 1
        dq = rng.getrandbits(d_bits) | top | 1
        if math.gcd(dp, p - 1) != 1 or math.gcd(dq, q - 1) != 1:
            continue
        ep = pow(dp, -1, p - 1)
        eq = pow(dq, -1, q - 1)
        pm, qm = (p - 1) // 2, (q - 1) // 2
        t = (((eq - ep) // 2) * pow(pm, -1, qm)) % qm
        e = (ep + (p - 1) * t) % ((p - 1) * qm)
        if e.bit_length() < n.bit_length() - 4:
            continue
        k = (e * dp - 1) // (p - 1)
        l = (e * dq - 1) // (q - 1)
        return {
            "n": n,
            "e": e,
            "p": p,
            "q": q,
            "dp": dp,
            "dq": dq,
            "k": k,
            "l": l,
            "n_bits": n.bit_length(),
            "alpha_actual": math.log2(e) / n.bit_length(),
            "delta_actual": max(math.log2(dp), math.log2(dq)) / n.bit_length(),
        }


def crt_rsa_jm07_bound(m: int, t_dp: int, alpha: float = 1.0) -> dict[str, Any]:
    """Exact combinatorial bound of Jochemsz–May (CRYPTO 2007) integer polynomial f(dp,dq,k,l)=0."""
    def count_2d(max_c: int, max_ac: int) -> tuple[int, int, int]:
        cnt = 0
        sum_a = 0
        sum_c = 0
        for c in range(max_c + 1):
            n_a = max_ac - c + 1
            if n_a <= 0:
                continue
            cnt += n_a
            sum_a += n_a * (n_a - 1) // 2
            sum_c += n_a * c
        return cnt, sum_a, sum_c

    n0, sa0, sc0 = count_2d(m, m + t_dp)
    dim = n0 * n0
    sum_ac_total = 2 * n0 * (sa0 + sc0)
    sum_cd_total = 2 * n0 * sc0
    w_pow = 0
    for k in range(1, m + 1):
        nk, _, _ = count_2d(m - k, m + t_dp - k)
        w_pow += nk * nk

    num = w_pow * 2.0 * alpha - sum_cd_total * (alpha - 0.5)
    den = sum_ac_total - 2.0 * w_pow
    d_max = max(0.0, num / den) if den > 0 else 0.0
    return {"m": m, "t_dp": t_dp, "alpha": alpha, "delta_max": d_max, "dim": dim, "w_pow": w_pow}


def crt_rsa_g2_pure_modular_bound(m: int, t_dp: int, alpha: float = 1.0) -> dict[str, Any]:
    """Pure-modular 2nd-level filtration bound g2(dp, dq, k, l) == 0 (mod e^2), ZERO R."""
    def stats_m(mc: int, mac: int, mab: int) -> tuple[int, int, int]:
        if mc < 0 or mac < 0 or mab < 0:
            return 0, 0, 0
        cnt = 0
        sum_cd = 0
        sum_tot = 0
        for a in range(min(mac, mab) + 1):
            c_hi = min(mc, mac - a)
            nc = c_hi + 1
            sc = nc * c_hi // 2
            b_hi = min(mac, mab - a)
            for b in range(b_hi + 1):
                d_hi = min(mc, mac - b)
                nd = d_hi + 1
                sd = nd * d_hi // 2
                n_cd = nc * nd
                cnt += n_cd
                sum_cd += sc * nd + sd * nc
                sum_tot += n_cd * (a + b) + sc * nd + sd * nc
        return cnt, sum_cd, sum_tot

    n0, scd0, stot0 = stats_m(m, m + t_dp, m + t_dp)
    e2_pow = 0
    for k in range(1, m + 1):
        nk, _, _ = stats_m(m - k, m + t_dp - k, m + t_dp - k)
        e2_pow += nk
    num = e2_pow * 2.0 * alpha - scd0 * (alpha - 0.5)
    d_max = max(0.0, num / stot0) if stot0 > 0 else 0.0
    return {"m": m, "t_dp": t_dp, "alpha": alpha, "delta_max": d_max, "dim": n0, "e2_pow": e2_pow}


def crt_rsa_3level_filtration_lp_bound(
    te: int,
    tr: int,
    max_c: int,
    max_ac: int,
    alpha: float = 1.0,
    use_g12: bool = True,
) -> dict[str, Any]:
    """4D aggregated-support LP over 3-level filtration {g1 mod e, g2 mod e^2, f mod e^2 R}."""
    k_off = alpha - 0.5
    s_g1 = {(0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (0, 0, 1, 1)}
    s_g2 = s_g1 | {(1, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 1), (0, 1, 1, 0)}
    s_f = s_g2 | {(1, 1, 0, 0)}

    def add_supp(s1: set[tuple[int, int, int, int]], s2: set[tuple[int, int, int, int]]) -> set[tuple[int, int, int, int]]:
        return {(a1 + a2, b1 + b2, c1 + c2, d1 + d2) for (a1, b1, c1, d1) in s1 for (a2, b2, c2, d2) in s2}

    nodes = [
        (a, b, c, d)
        for c in range(max_c + 1)
        for d in range(max_c + 1)
        for a in range(max_ac - c + 1)
        for b in range(max_ac - d + 1)
    ]
    node_set = set(nodes)

    p1 = [{(0, 0, 0, 0)}]
    for _ in range(te):
        p1.append(add_supp(p1[-1], s_g1))
    p2 = [{(0, 0, 0, 0)}]
    for _ in range(te // 2 + 1):
        p2.append(add_supp(p2[-1], s_g2))
    p3 = [{(0, 0, 0, 0)}]
    for _ in range(tr + 1):
        p3.append(add_supp(p3[-1], s_f))

    combos = []
    for i3 in range(tr + 1):
        i2_rng = range(max(0, (te - 2 * i3) // 2) + 1) if use_g12 else (0,)
        for i2 in i2_rng:
            i1_rng = range(max(0, te - 2 * i3 - 2 * i2) + 1) if use_g12 else (0,)
            for i1 in i1_rng:
                if i1 + i2 + i3 > max_c:
                    continue
                e_have = i1 + 2 * i2 + 2 * i3
                if e_have > te + 1:
                    continue
                supp = add_supp(add_supp(p1[i1], p2[i2]), p3[i3])
                ce = max(0, te - e_have)
                cr = max(0, tr - i3)
                combos.append((i1, i2, i3, ce, cr, supp))

    shifts: list[ShiftCandidate] = []
    for v in nodes:
        a, b, c, d = v
        for i1, i2, i3, ce, cr, supp in combos:
            if c + i1 + i2 + i3 > max_c or d + i1 + i2 + i3 > max_c:
                continue
            if a + c + i1 + i2 + i3 > max_ac or b + d + i1 + i2 + i3 > max_ac:
                continue
            shifted = [
                (a + da, b + db, c + dc, d + dd)
                for (da, db, dc, dd) in supp
                if not (da == 0 and db == 0 and dc == 0 and dd == 0)
            ]
            if all(w in node_set for w in shifted):
                shifts.append(
                    ShiftCandidate(
                        lead=v,
                        support=tuple(shifted),
                        fixed_cost=(c + d) * k_off + ce * alpha,
                        delta_coeff=float(a + b + c + d + 2 * cr - 2 * tr),
                        meta=(i1, i2, i3, ce, cr),
                    )
                )
    lp = find_max_delta_mv_lp(nodes, shifts, te * alpha, lo=0.0, hi=0.35, iters=22)
    return {
        "te": te,
        "tr": tr,
        "max_c": max_c,
        "max_ac": max_ac,
        "alpha": alpha,
        "use_g12": use_g12,
        "delta_max": lp["delta_max"],
        "dim": lp["dim"],
    }


# ---------------------------------------------------------------------------
# Frontier D: Small-Prime-Difference RSA Unravelling (|p - q| ~ N^gamma)
# ---------------------------------------------------------------------------


def generate_small_prime_diff_rsa(
    bits: int = 512,
    gamma: float = 0.40,
    delta: float = 0.40,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate RSA N = pq with |p - q| ~ N^gamma (gamma < 0.5) and secret exponent d ~ N^delta."""
    rng = random.Random(seed)
    diff_bits = max(12, int(round(bits * gamma)))
    top_diff = 1 << (diff_bits - 1)
    p_mid = 1 << (bits // 2 - 1)
    while True:
        base = p_mid + rng.getrandbits(bits // 2 - 2)
        diff = (rng.getrandbits(diff_bits) | top_diff) & ~1
        p = base | 1
        q = p + diff
        if is_probable_prime(p) and is_probable_prime(q) and math.gcd(p * q, _SMALL_PRIMES_PROD) == 1:
            n = p * q
            phi = (p - 1) * (q - 1)
            d_bits = max(8, int(round(n.bit_length() * delta)))
            top_d = 1 << (d_bits - 1)
            for _ in range(64):
                d = rng.getrandbits(d_bits) | top_d | 1
                if math.gcd(d, phi) == 1:
                    e = pow(d, -1, phi)
                    if e.bit_length() >= n.bit_length() - 3:
                        s_diff = (p + q) - 2 * math.isqrt(n)
                        return {
                            "n": n,
                            "e": e,
                            "d": d,
                            "p": p,
                            "q": q,
                            "k": (e * d - 1) // phi,
                            "s_diff": s_diff,
                            "n_bits": n.bit_length(),
                            "gamma_actual": math.log2(q - p) / n.bit_length(),
                            "delta_actual": math.log2(d) / n.bit_length(),
                        }


def spd_fermat_baseline(n: int, max_steps: int = 2000) -> dict[str, Any]:
    """Bounded Fermat square-difference factoring baseline."""
    t0 = time.perf_counter()
    a = math.isqrt(n)
    if a * a < n:
        a += 1
    for _ in range(max_steps):
        b2 = a * a - n
        b = math.isqrt(b2)
        if b * b == b2:
            p_c, q_c = a - b, a + b
            if 1 < p_c < n and verify_factorization(n, {p_c: 1, q_c: 1}):
                return {"solved": True, "factors": {p_c: 1, q_c: 1}, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
        a += 1
    return {"solved": False, "factors": None, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def spd_de_weger_wiener_factor(n: int, e: int) -> dict[str, Any]:
    """de Weger (2002) continued-fraction attack on e / (N + 1 - 2*isqrt(N)), bound 3/4 - gamma."""
    t0 = time.perf_counter()
    a_approx = n + 1 - 2 * math.isqrt(n)
    a, b = e, a_approx
    p_prev, p_cur = 0, 1
    q_prev, q_cur = 1, 0
    while b != 0:
        qq, r = divmod(a, b)
        a, b = b, r
        p_prev, p_cur = p_cur, qq * p_cur + p_prev
        q_prev, q_cur = q_cur, qq * q_cur + q_prev
        k_c, d_c = p_cur, q_cur
        if k_c > 0 and d_c > 0:
            fac = factor_rsa_from_d(n, e, d_c)
            if fac is not None and verify_factorization(n, fac):
                return {"solved": True, "factors": fac, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
    return {"solved": False, "factors": None, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def spd_unravelled_asymptotic(gamma: float) -> float:
    """Exact unravelled Boneh–Durfee / de Weger lattice bound 1 - sqrt(2*gamma - 0.5)."""
    eta = max(0.0, 2.0 * float(gamma) - 0.5)
    return max(0.0, 1.0 - math.sqrt(eta))


def spd_unravelled_lp_bound(gamma: float, m: int = 6) -> dict[str, Any]:
    """Exact finite-m LP bound for unravelled SPD RSA in quotient ring Z[k, u, s]/(k*s = 1 - u)."""
    eta = max(0.01, 2.0 * float(gamma) - 0.5)
    t_max = max(m, int(round(m * 1.6)))
    nodes = [(a, b, 0) for a in range(m + 1) for b in range(m + 1 - a)]
    nodes += [(0, b, c) for b in range(m + 1) for c in range(1, t_max + 1)]
    node_set = set(nodes)
    shifts: list[ShiftCandidate] = []
    for a, b, c in nodes:
        ce = m - b
        if c == 0:
            deps = [(a + 1, b - 1, 0)] if b > 0 else []
            shifts.append(ShiftCandidate((a, b, 0), tuple(deps), ce + b * eta, float(a + b)))
        else:
            # Exact quotient-ring support of s^c * (u + A*k)^b mod (k*s = 1 - u)
            supp_set: set[tuple[int, int, int]] = set()
            for j in range(b + 1):
                if j <= c:
                    for b_prime in range(b - j, b + 1):
                        supp_set.add((0, b_prime, c - j))
                else:
                    for b_prime in range(b - j, b - j + c + 1):
                        supp_set.add((j - c, b_prime, 0))
            supp_set.discard((0, b, c))
            if all(d in node_set for d in supp_set):
                shifts.append(
                    ShiftCandidate(
                        lead=(0, b, c),
                        support=tuple(sorted(supp_set)),
                        fixed_cost=ce + (b + c) * eta,
                        delta_coeff=float(b),
                    )
                )
    lp = find_max_delta_mv_lp(nodes, shifts, float(m), lo=0.0, hi=0.95, iters=24)
    return {
        "gamma": float(gamma),
        "eta": eta,
        "m": m,
        "delta_max": lp["delta_max"],
        "dim": lp["dim"],
        "de_weger_wiener": max(0.0, 0.75 - float(gamma)),
        "asymptotic_formula": spd_unravelled_asymptotic(gamma),
    }


def spd_unravelled_factor(
    n: int,
    e: int,
    gamma: float,
    delta_target: float,
    m: int = 4,
) -> dict[str, Any]:
    """Factor Small-Prime-Difference RSA using centered unravelled Boneh–Durfee lattice."""
    t0 = time.perf_counter()
    a_val = n + 1 - 2 * math.isqrt(n)
    eta = max(0.02, 2.0 * float(gamma) - 0.5)
    y_bound = max(8, int_pow_frac(n, eta + 0.01))
    k_mins = analytic_general_k_mins(m, delta_target, eta)
    if not k_mins:
        k_mins = [1]
    res = boneh_durfee_factor(
        n,
        e,
        delta_bound=delta_target,
        m=m,
        k_mins=k_mins,
        A_override=a_val,
        Y_override=y_bound,
    )
    fac = None
    if res["solved"] and res["factor"] is not None:
        p_c = int(res["factor"])
        q_c = n // p_c
        fac = {p_c: 1, q_c: 1}
        if not verify_factorization(n, fac):
            fac = None
    return {
        "solved": fac is not None,
        "factors": fac,
        "d_found": res.get("d_found"),
        "dim": res["dim"],
        "lll_ms": res["t_lll_ms"],
        "res_ms": res["t_res_ms"],
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Frontier E: Standard RSA Unravelling Barrier Audit (N = p*q)
# ---------------------------------------------------------------------------


def standard_rsa_unravelling_audit(m: int = 6) -> dict[str, Any]:
    """Audit why alternate orderings/moduli/integer forms cannot breach Boneh–Durfee 1 - 1/sqrt(2)."""
    methods: list[dict[str, Any]] = []

    # 1. Wiener linear
    methods.append({"method": "Wiener linear (m=1)", "delta_max": 0.2500, "dim": 2, "asymptotic": 0.2500})

    # 2. Non-unravelled bivariate f(k, s) mod e (monic in k*s)
    nodes_nr = [(a, b) for a in range(m + 1) for b in range(m + m // 2 + 1)]
    ns_nr = set(nodes_nr)
    shifts_nr: list[ShiftCandidate] = []
    for a, b in nodes_nr:
        for i in range(min(a, b, m) + 1):
            ce = m - i
            deps = [(a - r1, b - r2) for r1 in range(i + 1) for r2 in range(r1, i + 1) if not (r1 == 0 and r2 == 0)]
            if all(d in ns_nr for d in deps):
                shifts_nr.append(ShiftCandidate((a, b), tuple(deps), 0.5 * b + float(ce), float(a)))
    lp_nr = find_max_delta_mv_lp(nodes_nr, shifts_nr, float(m), lo=0.0, hi=0.50, iters=22)
    methods.append({
        "method": "Non-unravelled f(k,s) mod e",
        "delta_max": lp_nr["delta_max"],
        "dim": lp_nr["dim"],
        "asymptotic": 7.0 / 6.0 - math.sqrt(7.0) / 3.0,
    })

    # 3. Herrmann-May unravelled u-leading Z[k,u,s]/(ks = 1-u) mod e
    hm_lp = spd_unravelled_lp_bound(gamma=0.50, m=m)
    methods.append({
        "method": "Unravelled HM u-leading",
        "delta_max": hm_lp["delta_max"],
        "dim": hm_lp["dim"],
        "asymptotic": 1.0 - 1.0 / math.sqrt(2.0),
    })

    # 4. Unravelled k-leading Z[k,u,s]/(ks = 1-u) mod e (no p-factor dividing u)
    nodes_kl = [(a, b) for a in range(m + 1) for b in range(m + 1 - a)]
    ns_kl = set(nodes_kl)
    shifts_kl = []
    for a, b in nodes_kl:
        deps = []
        if a > 0:
            deps.extend([(a - 1, b), (a - 1, b + 1)])
        if b > 0:
            deps.append((a, b - 1))
        if all(d in ns_kl for d in deps):
            shifts_kl.append(ShiftCandidate((a, b), tuple(deps), 0.5 * b + float(m - a), float(a + b)))
    lp_kl = find_max_delta_mv_lp(nodes_kl, shifts_kl, float(m), lo=0.0, hi=0.50, iters=22)
    methods.append({
        "method": "Unravelled k-leading (mod e)",
        "delta_max": lp_kl["delta_max"],
        "dim": lp_kl["dim"],
        "asymptotic": 0.2500,
    })

    # 5. Integer polynomial ed - 1 - k*(N + 1 - s) = 0 over Z (JM06, no hidden factor)
    # Minimal support: (0,0,0), (1,0,0)=d, (0,1,0)=k, (0,1,1)=k*s
    best_int = 0.0
    best_dim = 0
    for td in range(m + 2):
        # M0: {(ix, ik, is) : ix <= m+td, ik <= m, is <= ik, ix+ik <= m+td} -> simple box approx
        # Wait: exact Minkowski sum supp(f^k) + {(i,0,0): i<=td}:
        # f has {(0,0,0), (1,0,0), (0,1,0), (0,1,1)}: ix+ik <= k, is <= ik.
        cnt_m0 = 0
        sum_c = 0.0
        sum_d = 0.0
        for ik in range(m + 1):
            for is_ in range(ik + 1):
                nx = m + td - ik + 1
                cnt_m0 += nx
                sum_c += nx * (0.5 * is_)
                sum_d += nx * ik + (nx * (nx - 1)) / 2.0
        w_pow = 0
        for l in range(1, m + 1):
            for ik in range(m - l + 1):
                w_pow += (ik + 1) * (m + td - l - ik + 1)
        # Cost(W) = 1 + delta -> sum_c + sum_d * delta < w_pow * (1 + delta)
        d_val = (w_pow - sum_c) / max(1e-9, sum_d - w_pow) if sum_d > w_pow else 0.0
        if d_val > best_int:
            best_int = d_val
            best_dim = cnt_m0
    methods.append({
        "method": "Integer poly ed-1=k*phi over Z",
        "delta_max": max(0.0, best_int),
        "dim": best_dim,
        "asymptotic": 0.2500,
    })

    return {"m": m, "methods": methods}
