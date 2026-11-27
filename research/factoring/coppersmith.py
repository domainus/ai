"""Coppersmith's polynomial-time lattice attack & 50% bit-leakage phase-transition lab."""

from __future__ import annotations

import math
import random
import time
from typing import Any

import mpmath
import numpy as np

from research.factoring.lll_bigint import lll_reduce_auto
from research.factoring.math_utils import is_probable_prime


def _poly_mul(a: list[int], b: list[int]) -> list[int]:
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                res[i + j] += ai * bj
    return res


def _eval_poly_and_deriv(coeffs: list[int], x: int) -> tuple[int, int]:
    """Evaluate P(x) and P'(x) via Horner's method."""
    p_val = 0
    dp_val = 0
    for c in reversed(coeffs):
        dp_val = dp_val * x + p_val
        p_val = p_val * x + c
    return p_val, dp_val


def _polish_root_newton(coeffs: list[int], x_init: int, bound_x: int) -> int | None:
    """Big-integer Newton root polish + neighbor scan; returns exact root if P(x)==0."""
    x = x_init
    for _ in range(36):
        val, dval = _eval_poly_and_deriv(coeffs, x)
        if val == 0:
            return x if abs(x) <= bound_x else None
        if dval == 0:
            break
        step = val // dval
        if step == 0:
            # Check small integer neighborhood
            for delta in (-2, -1, 0, 1, 2):
                cand = x + delta
                if abs(cand) <= bound_x and _eval_poly_and_deriv(coeffs, cand)[0] == 0:
                    return cand
            break
        x -= step
    for delta in (-2, -1, 0, 1, 2):
        cand = x + delta
        if abs(cand) <= bound_x and _eval_poly_and_deriv(coeffs, cand)[0] == 0:
            return cand
    return None


def find_small_integer_roots(poly_coeffs: list[int], X: int) -> list[int]:
    """Find all exact integer roots r of P(x) = sum(poly_coeffs[i] * x^i) with |r| <= X."""
    coeffs = list(poly_coeffs)
    while coeffs and coeffs[-1] == 0:
        coeffs.pop()
    deg = len(coeffs) - 1
    if deg <= 0:
        return []

    roots_found: set[int] = set()
    if coeffs[0] == 0:
        roots_found.add(0)

    if deg == 1:
        c0, c1 = coeffs[0], coeffs[1]
        if c0 % c1 == 0:
            r = -c0 // c1
            if abs(r) <= X:
                roots_found.add(r)
        return sorted(roots_found)

    # Scale polynomial to y = x / X in [-1, 1] without float overflow
    v_scaled = [c * pow(X, i) for i, c in enumerate(coeffs)]
    while v_scaled and v_scaled[-1] == 0:
        v_scaled.pop()
    if len(v_scaled) <= 1:
        return sorted(roots_found)

    max_bits = max((abs(v).bit_length() for v in v_scaled), default=0)
    shift = max(0, max_bits - 60)
    v_float = [float(v >> shift) for v in v_scaled]
    while v_float and v_float[-1] == 0.0:
        v_float.pop()

    if len(v_float) >= 2:
        try:
            np_r = np.roots(v_float[::-1])
            for z in np_r:
                if abs(z.imag) < 1e-4 and abs(z.real) <= 1.05:
                    x_est = int(round(float(z.real) * X))
                    r = _polish_root_newton(coeffs, x_est, X)
                    if r is not None:
                        roots_found.add(r)
        except Exception:
            pass

    if roots_found:
        return sorted(roots_found)

    # Fallback: arbitrary-precision mpmath.polyroots when X is huge or roots are clustered
    prec = max(128, X.bit_length() + 96)
    with mpmath.workprec(prec):
        mp_v = [mpmath.mpf(v >> max(0, max_bits - prec)) for v in v_scaled]
        while mp_v and mp_v[-1] == 0:
            mp_v.pop()
        if len(mp_v) >= 2:
            try:
                mp_r = mpmath.polyroots(mp_v[::-1], maxsteps=120, extraprec=64)
                for z in mp_r:
                    if abs(mpmath.im(z)) < mpmath.mpf("1e-6") and abs(mpmath.re(z)) <= mpmath.mpf("1.02"):
                        x_est = int(mpmath.nint(mpmath.re(z) * X))
                        r = _polish_root_newton(coeffs, x_est, X)
                        if r is not None:
                            roots_found.add(r)
            except Exception:
                pass

    return sorted(roots_found)


def choose_coppersmith_params(n_bits: int, x_bits: int, max_m: int = 8) -> tuple[int, int]:
    """Select smallest balanced (m, t) satisfying Howgrave-Graham bound for bound X ~ 2^x_bits."""
    for m in range(2, max_m + 1):
        cap = n_bits * (m - 1) / (2.0 * (2 * m - 1)) - 2.0
        if x_bits <= cap:
            return m, m
    return max_m, max_m


def coppersmith_high_bits(
    n: int,
    p_high: int,
    unknown_bits: int,
    m: int | None = None,
    t: int | None = None,
    centered: bool = True,
) -> dict[str, Any]:
    """Factor N = p*q in polynomial time when the lower `unknown_bits` of p are unknown."""
    t_start = time.perf_counter()
    if centered and unknown_bits >= 2:
        p_tilde = p_high + (1 << (unknown_bits - 1))
        X = 1 << (unknown_bits - 1)
    else:
        p_tilde = p_high
        X = 1 << max(1, unknown_bits)

    n_bits = n.bit_length()
    if m is None or t is None:
        m_auto, t_auto = choose_coppersmith_params(n_bits, X.bit_length())
        m = m if m is not None else m_auto
        t = t if t is not None else t_auto

    d = m + t
    f = [p_tilde, 1]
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

    t_lll0 = time.perf_counter()
    reduced = lll_reduce_auto(rows, delta=0.99)
    t_lll_ms = (time.perf_counter() - t_lll0) * 1000.0

    t_roots0 = time.perf_counter()
    solved = False
    factor_found: int | None = None
    root_found: int | None = None
    for r_idx in range(min(4, d)):
        row = reduced[r_idx]
        poly_coeffs = [row[i] // x_pows[i] for i in range(d)]
        roots = find_small_integer_roots(poly_coeffs, X)
        for rt in roots:
            cand = p_tilde + rt
            g = math.gcd(cand, n)
            if 1 < g < n:
                other = n // g
                if is_probable_prime(g):
                    factor_found = g
                    root_found = rt
                    solved = True
                    break
                if is_probable_prime(other):
                    factor_found = other
                    root_found = rt
                    solved = True
                    break
        if solved:
            break

    t_roots_ms = (time.perf_counter() - t_roots0) * 1000.0
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "solved": solved,
        "factor": factor_found,
        "root": root_found,
        "elapsed_ms": elapsed_ms,
        "t_lll_ms": t_lll_ms,
        "t_roots_ms": t_roots_ms,
        "m": m,
        "t": t,
        "dim": d,
        "unknown_bits": unknown_bits,
        "effective_x_bits": X.bit_length(),
        "n_bits": n_bits,
    }


def coppersmith_hybrid_cliff(
    n: int,
    p_true: int,
    known_frac: float,
    m: int = 5,
    t: int = 5,
    max_guesses: int = 64,
    seed: int = 123,
) -> dict[str, Any]:
    """Evaluate 1-shot Coppersmith + prefix brute-force hybrid across the 50% bit-leakage cliff."""
    p_bits = p_true.bit_length()
    u_bits = max(1, round(p_bits * (1.0 - known_frac)))
    p_high = (p_true >> u_bits) << u_bits

    # Howgrave-Graham capacity (centered gains +1 bit in u_bits)
    u_cap = max(1, int(n.bit_length() * (m - 1) / (2.0 * (2 * m - 1))))

    if u_bits <= u_cap:
        res = coppersmith_high_bits(n, p_high, u_bits, m=m, t=t, centered=True)
        return {
            "known_frac": known_frac,
            "unknown_bits": u_bits,
            "guess_bits": 0,
            "search_space": 1,
            "guesses_run": 1,
            "solved_1shot": res["solved"],
            "solved_hybrid": res["solved"],
            "capped_out_of_budget": False,
            "elapsed_ms": res["elapsed_ms"],
            "estimated_total_ms": res["elapsed_ms"],
            "factor": res["factor"],
        }

    # Test 1-shot first to observe pure Coppersmith boundary behavior
    res_1shot = coppersmith_high_bits(n, p_high, u_bits, m=m, t=t, centered=True)
    if res_1shot["solved"]:
        return {
            "known_frac": known_frac,
            "unknown_bits": u_bits,
            "guess_bits": 0,
            "search_space": 1,
            "guesses_run": 1,
            "solved_1shot": True,
            "solved_hybrid": True,
            "capped_out_of_budget": False,
            "elapsed_ms": res_1shot["elapsed_ms"],
            "estimated_total_ms": res_1shot["elapsed_ms"],
            "factor": res_1shot["factor"],
        }

    guess_bits = u_bits - u_cap
    total_space = 1 << guess_bits
    rng = random.Random(seed ^ (n & 0xFFFFFFFF) ^ u_bits)
    rem_unknown = u_bits - guess_bits

    t0 = time.perf_counter()
    if total_space <= max_guesses:
        order = list(range(total_space))
        rng.shuffle(order)
        for idx, g_prefix in enumerate(order, start=1):
            cand_high = p_high + (g_prefix << rem_unknown)
            r = coppersmith_high_bits(n, cand_high, rem_unknown, m=m, t=t, centered=True)
            if r["solved"]:
                elapsed = (time.perf_counter() - t0) * 1000.0
                return {
                    "known_frac": known_frac,
                    "unknown_bits": u_bits,
                    "guess_bits": guess_bits,
                    "search_space": total_space,
                    "guesses_run": idx,
                    "solved_1shot": False,
                    "solved_hybrid": True,
                    "capped_out_of_budget": False,
                    "elapsed_ms": elapsed,
                    "estimated_total_ms": elapsed,
                    "factor": r["factor"],
                }
        elapsed = (time.perf_counter() - t0) * 1000.0
        return {
            "known_frac": known_frac,
            "unknown_bits": u_bits,
            "guess_bits": guess_bits,
            "search_space": total_space,
            "guesses_run": total_space,
            "solved_1shot": False,
            "solved_hybrid": False,
            "capped_out_of_budget": False,
            "elapsed_ms": elapsed,
            "estimated_total_ms": elapsed,
            "factor": None,
        }

    # Search space exceeds budget: measure real per-guess cost over `max_guesses` samples
    sampled = set()
    while len(sampled) < min(max_guesses, 8):
        sampled.add(rng.randrange(total_space))
    for g_prefix in sampled:
        cand_high = p_high + (g_prefix << rem_unknown)
        r = coppersmith_high_bits(n, cand_high, rem_unknown, m=m, t=t, centered=True)
        if r["solved"]:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return {
                "known_frac": known_frac,
                "unknown_bits": u_bits,
                "guess_bits": guess_bits,
                "search_space": total_space,
                "guesses_run": len(sampled),
                "solved_1shot": False,
                "solved_hybrid": True,
                "capped_out_of_budget": False,
                "elapsed_ms": elapsed,
                "estimated_total_ms": elapsed,
                "factor": r["factor"],
            }
    elapsed = (time.perf_counter() - t0) * 1000.0
    per_guess_ms = elapsed / len(sampled)
    return {
        "known_frac": known_frac,
        "unknown_bits": u_bits,
        "guess_bits": guess_bits,
        "search_space": total_space,
        "guesses_run": len(sampled),
        "solved_1shot": False,
        "solved_hybrid": False,
        "capped_out_of_budget": True,
        "elapsed_ms": elapsed,
        "estimated_total_ms": per_guess_ms * (total_space / 2.0),
        "factor": None,
    }
