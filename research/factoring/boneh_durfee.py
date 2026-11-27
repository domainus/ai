"""Boneh-Durfee / Herrmann-May multivariate Coppersmith & automated shift-lattice discovery."""

from __future__ import annotations

import math
import random
import time
from typing import Any

import sympy

from research.factoring.coppersmith import find_small_integer_roots
from research.factoring.lll_bigint import bkz_reduce_fast, lll_reduce_fast
from research.factoring.math_utils import (
    generate_balanced_semiprime,
    verify_factorization,
)
from research.factoring.native_resultant import NATIVE_RESULTANT_AVAILABLE, resultant_y_c


def generate_small_d_rsa(bits: int, delta: float, rng: random.Random) -> dict[str, int | float]:
    """Generate an RSA modulus N = p*q with secret exponent d ≈ N^delta."""
    n, p, q = generate_balanced_semiprime(bits, rng)
    phi = (p - 1) * (q - 1)
    d_bits = max(8, round(bits * delta))
    top_mask = 1 << (d_bits - 1)

    while True:
        d_sec = rng.getrandbits(d_bits) | top_mask | 1
        if math.gcd(d_sec, phi) != 1:
            continue
        e_pub = pow(d_sec, -1, phi)
        if e_pub.bit_length() >= bits - 3:
            k_true = (e_pub * d_sec - 1) // phi
            return {
                "bits": bits,
                "delta": delta,
                "n": n,
                "e": e_pub,
                "d": d_sec,
                "p": p,
                "q": q,
                "k": k_true,
                "s": -(p + q),
            }


def wiener_attack(n: int, e: int) -> dict[str, Any]:
    """Classical Wiener continued-fraction attack (succeeds up to d < N^0.25 / 3)."""
    t0 = time.perf_counter()
    a, b = e, n
    p_prev, p_cur = 0, 1
    q_prev, q_cur = 1, 0
    checked = 0

    while b != 0:
        q_quot, r = divmod(a, b)
        a, b = b, r
        p_next = q_quot * p_cur + p_prev
        q_next = q_quot * q_cur + q_prev
        p_prev, p_cur = p_cur, p_next
        q_prev, q_cur = q_cur, q_next

        k_cand, d_cand = p_cur, q_cur
        checked += 1
        if k_cand > 0 and d_cand > 0 and (e * d_cand - 1) % k_cand == 0:
            phi_cand = (e * d_cand - 1) // k_cand
            s_sum = n - phi_cand + 1
            if s_sum > 0:
                disc = s_sum * s_sum - 4 * n
                if disc >= 0:
                    sq = math.isqrt(disc)
                    if sq * sq == disc:
                        p_cand = (s_sum - sq) // 2
                        if 1 < p_cand < n and n % p_cand == 0:
                            q_cand = n // p_cand
                            if verify_factorization(n, {p_cand: 1, q_cand: 1}):
                                return {
                                    "solved": True,
                                    "factor": p_cand,
                                    "d_found": d_cand,
                                    "convergents_checked": checked,
                                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                                }

    return {
        "solved": False,
        "factor": None,
        "d_found": None,
        "convergents_checked": checked,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def mul_u_poly(
    p1: dict[tuple[int, int, int], int],
    p2: dict[tuple[int, int, int], int],
) -> dict[tuple[int, int, int], int]:
    """Multiply two polynomials in Z[u, x, y] while unravelling x*y = u - 1."""
    out: dict[tuple[int, int, int], int] = {}
    for (a1, b1, c1), v1 in p1.items():
        if v1 == 0:
            continue
        for (a2, b2, c2), v2 in p2.items():
            if v2 == 0:
                continue
            a = a1 + a2
            b = b1 + b2
            c = c1 + c2
            mn = b if b < c else c
            if mn == 0:
                key = (a, b, c)
                out[key] = out.get(key, 0) + v1 * v2
            else:
                b -= mn
                c -= mn
                prod = v1 * v2
                for r in range(mn + 1):
                    sgn = -1 if ((mn - r) & 1) else 1
                    key = (a + r, b, c)
                    out[key] = out.get(key, 0) + prod * sgn * math.comb(mn, r)
    return {k: v for k, v in out.items() if v != 0}


def poly_xy_from_u(u_poly: dict[tuple[int, int, int], int]) -> dict[tuple[int, int], int]:
    """Substitute u = 1 + x*y back into Z[x, y]."""
    out: dict[tuple[int, int], int] = {}
    for (a, b, c), coeff in u_poly.items():
        if coeff == 0:
            continue
        for r in range(a + 1):
            key = (b + r, c + r)
            out[key] = out.get(key, 0) + coeff * math.comb(a, r)
    return {k: v for k, v in out.items() if v != 0}


def is_valid_k_mins(k_mins: list[int], m: int) -> bool:
    """Check 1 <= k_1 < k_2 < ... < k_t <= m for exact square triangular closure."""
    prev = 0
    for km in k_mins:
        if km <= prev or km > m:
            return False
        prev = km
    return True


def score_shift_profile(
    m: int,
    delta: float,
    n_bits: int,
    k_mins: list[int],
) -> dict[str, Any]:
    """Compute exact asymptotic & finite-N determinant slack for shift profile `k_mins`."""
    if not is_valid_k_mins(k_mins, m):
        raise ValueError(f"Invalid k_mins={k_mins} for m={m}")

    total_exp = 0.0
    dim = 0
    for k in range(m + 1):
        for i in range(m - k + 1):
            total_exp += m + delta * i + (delta - 0.5) * k
            dim += 1
    for j_idx, km in enumerate(k_mins, start=1):
        for k in range(km, m + 1):
            total_exp += m + 0.5 * j_idx + (delta - 0.5) * k
            dim += 1

    avg_exp = total_exp / dim
    asymptotic_slack = m - avg_exp
    hermite_penalty = (0.032 * dim + 0.5 * math.log2(max(dim, 2))) / max(1, n_bits)
    finite_slack = asymptotic_slack - hermite_penalty
    return {
        "m": m,
        "delta": delta,
        "n_bits": n_bits,
        "k_mins": list(k_mins),
        "dim": dim,
        "avg_exp": avg_exp,
        "asymptotic_slack": asymptotic_slack,
        "finite_slack": finite_slack,
    }


def analytic_bd_k_mins(m: int, delta: float) -> list[int]:
    """Boneh-Durfee / Herrmann-May analytic threshold k_min(j) = ceil(j / (1 - 2*delta))."""
    if delta >= 0.499:
        return []
    alpha = 1.0 / (1.0 - 2.0 * delta)
    out: list[int] = []
    prev = 0
    j = 1
    while True:
        km = max(prev + 1, int(math.ceil(alpha * j)))
        if km > m:
            break
        out.append(km)
        prev = km
        j += 1
    return out


def hill_climb_shift_profile(
    m: int,
    delta: float,
    n_bits: int = 512,
) -> dict[str, Any]:
    """Automated hill-climber discovering optimal triangular shift-polynomial profiles `k_mins`."""
    cur: list[int] = []
    cur_eval = score_shift_profile(m, delta, n_bits, cur)
    history: list[dict[str, Any]] = [
        {"step": 0, "action": "init_x_only", **cur_eval}
    ]

    def _neighbors(prof: list[int]) -> list[tuple[str, list[int]]]:
        cands: list[tuple[str, list[int]]] = []
        start_k = (prof[-1] + 1) if prof else 1
        for k_new in range(start_k, m + 1):
            cands.append((f"append({k_new})", prof + [k_new]))
        if prof:
            cands.append((f"pop({prof[-1]})", prof[:-1]))
        for idx, val in enumerate(prof):
            lo = (prof[idx - 1] + 1) if idx > 0 else 1
            hi = (prof[idx + 1] - 1) if idx + 1 < len(prof) else m
            if val - 1 >= lo:
                nxt = prof[:]
                nxt[idx] = val - 1
                cands.append((f"dec_j{idx+1}->{val-1}", nxt))
            if val + 1 <= hi:
                nxt = prof[:]
                nxt[idx] = val + 1
                cands.append((f"inc_j{idx+1}->{val+1}", nxt))
        for pos in range(len(prof) + 1):
            lo = (prof[pos - 1] + 1) if pos > 0 else 1
            hi = (prof[pos] - 1) if pos < len(prof) else m
            if lo <= hi:
                mid = (lo + hi) // 2
                nxt = prof[:pos] + [mid] + prof[pos:]
                cands.append((f"insert@{pos}={mid}", nxt))
        return cands

    seen: set[tuple[int, ...]] = {tuple(cur)}
    step = 1
    while True:
        best_cand: tuple[str, dict[str, Any]] | None = None
        for act, cand in _neighbors(cur):
            t_key = tuple(cand)
            if t_key in seen:
                continue
            seen.add(t_key)
            ev = score_shift_profile(m, delta, n_bits, cand)
            better = (ev["finite_slack"] > cur_eval["finite_slack"] + 1e-6) or (
                abs(ev["finite_slack"] - cur_eval["finite_slack"]) <= 1e-6
                and ev["dim"] < cur_eval["dim"]
            )
            if better:
                if best_cand is None or ev["finite_slack"] > best_cand[1]["finite_slack"] + 1e-6:
                    best_cand = (act, ev)
        if best_cand is None:
            break
        act, cur_eval = best_cand
        cur = cur_eval["k_mins"]
        history.append({"step": step, "action": act, **cur_eval})
        step += 1

    x_only_eval = score_shift_profile(m, delta, n_bits, [])
    full_hm_eval = score_shift_profile(m, delta, n_bits, list(range(1, m + 1)))
    analytic_eval = score_shift_profile(m, delta, n_bits, analytic_bd_k_mins(m, delta))
    return {
        "best_k_mins": cur,
        "best_eval": cur_eval,
        "x_only_eval": x_only_eval,
        "full_hm_eval": full_hm_eval,
        "analytic_eval": analytic_eval,
        "history": history,
    }


def build_unravelled_basis(
    n: int,
    e: int,
    delta_bound: float,
    m: int,
    k_mins: list[int],
    A_override: int | None = None,
    Y_override: int | None = None,
) -> dict[str, Any]:
    """Construct exact square lower-triangular Herrmann-May unravelled lattice basis."""
    if not is_valid_k_mins(k_mins, m):
        raise ValueError(f"Invalid k_mins={k_mins} for m={m}")

    exp_bits = math.log2(e) * (delta_bound + 0.003)
    int_bits = int(exp_bits)
    frac_bits = exp_bits - int_bits
    X = max(2, (int(round((2.0 ** frac_bits) * (1 << 40))) << int_bits) >> 40)
    Y = int(Y_override) if Y_override is not None else (3 * math.isqrt(n) + 4)
    U = X * Y + 1
    A = int(A_override) if A_override is not None else (n + 1)

    f_bar = {(1, 0, 0): 1, (0, 1, 0): A}  # u + A * x
    f_pows: list[dict[tuple[int, int, int], int]] = [{(0, 0, 0): 1}]
    for _ in range(m):
        f_pows.append(mul_u_poly(f_pows[-1], f_bar))

    e_pows = [pow(e, i) for i in range(m + 1)]
    polys: list[dict[tuple[int, int, int], int]] = []

    for k in range(m + 1):
        ek = e_pows[m - k]
        for i in range(m - k + 1):
            polys.append({(a, b + i, c): v * ek for (a, b, c), v in f_pows[k].items()})

    for j_idx, km in enumerate(k_mins, start=1):
        for k in range(km, m + 1):
            ek = e_pows[m - k]
            polys.append(mul_u_poly({(0, 0, j_idx): ek}, f_pows[k]))

    monoms = sorted(
        {mon for po in polys for mon in po},
        key=lambda t: (t[2], t[0] + t[1], t[0], t[1]),
    )
    if len(polys) != len(monoms):
        raise AssertionError(f"Expected square basis, got {len(polys)}x{len(monoms)}")

    u_pows = [1]
    x_pows = [1]
    y_pows = [1]
    max_a = max((a for a, _, _ in monoms), default=0)
    max_b = max((b for _, b, _ in monoms), default=0)
    max_c = max((c for _, _, c in monoms), default=0)
    for _ in range(max_a):
        u_pows.append(u_pows[-1] * U)
    for _ in range(max_b):
        x_pows.append(x_pows[-1] * X)
    for _ in range(max_c):
        y_pows.append(y_pows[-1] * Y)

    scales = [u_pows[a] * x_pows[b] * y_pows[c] for (a, b, c) in monoms]
    mon_idx = {mon: idx for idx, mon in enumerate(monoms)}
    dim = len(monoms)
    rows: list[list[int]] = []
    for po in polys:
        row = [0] * dim
        for mon, val in po.items():
            idx = mon_idx[mon]
            row[idx] = val * scales[idx]
        rows.append(row)

    return {
        "rows": rows,
        "monoms": monoms,
        "scales": scales,
        "X": X,
        "Y": Y,
        "U": U,
        "dim": dim,
    }


def _check_ks_candidate(n: int, e: int, k_cand: int, s_cand: int) -> tuple[int, int] | None:
    """Verify candidate root pair (k, s = -(p+q)) against N and recover (p, d)."""
    S_sum = -s_cand
    if k_cand <= 0 or S_sum <= 0:
        return None
    disc = S_sum * S_sum - 4 * n
    if disc < 0:
        return None
    sq = math.isqrt(disc)
    if sq * sq != disc:
        return None
    p_cand = (S_sum - sq) // 2
    if 1 < p_cand < n and n % p_cand == 0:
        q_cand = n // p_cand
        if verify_factorization(n, {p_cand: 1, q_cand: 1}):
            phi = (p_cand - 1) * (q_cand - 1)
            d_cand = (k_cand * phi + 1) // e
            return p_cand, d_cand
    return None


def _try_extract_homogeneous_ux(
    n: int,
    e: int,
    u_polys: list[tuple[int, dict[tuple[int, int, int], int]]],
) -> tuple[int | None, int | None, tuple[int, int] | None]:
    """Extract (k, u) -> (p, d) from homogeneous (u, x) relations (k_mins=[] regime)."""
    t_sym = sympy.Symbol("t")
    for idx, u_po in u_polys:
        if not u_po or not all(c == 0 for _, _, c in u_po):
            continue
        degs = {a + b for a, b, _ in u_po}
        if len(degs) != 1 or next(iter(degs)) < 1:
            continue
        poly_obj = sympy.Poly.from_dict(
            {(a,): sympy.ZZ(v) for (a, _, _), v in u_po.items()},
            t_sym,
            domain=sympy.ZZ,
        )
        if poly_obj.degree() < 1:
            continue
        for fac, _mult in poly_obj.factor_list()[1]:
            if fac.degree() != 1:
                continue
            c1, c0 = [int(c) for c in fac.all_coeffs()]
            g = math.gcd(abs(c1), abs(c0))
            if g == 0 or c1 == 0:
                continue
            k_cand = abs(c1) // g
            u_cand = (-c0 // g) if c1 > 0 else (c0 // g)
            if k_cand > 0 and (u_cand - 1) % k_cand == 0:
                s_cand = (u_cand - 1) // k_cand
                checked = _check_ks_candidate(n, e, k_cand, s_cand)
                if checked is not None:
                    return checked[0], checked[1], (idx, -1)
    return None, None, None


def _try_extract_factors(
    n: int,
    e: int,
    q_polys: list[dict[tuple[int, int], int]],
    X: int,
    Y: int,
    max_pairs: int = 4,
    use_native_resultant: bool = True,
    s_offset: int = 0,
) -> tuple[int | None, int | None, tuple[int, int] | None]:
    """Recover (k, s) -> (p, d) from bivariate polynomials Q_r(x, y) via CRT/dmp resultant."""
    use_c = bool(use_native_resultant and NATIVE_RESULTANT_AVAILABLE)
    ring_yx = None
    dense_polys = None
    if not use_c:
        from sympy.polys.euclidtools import dmp_resultant
        from sympy.polys.rings import ring

        ring_yx, _, _ = ring("y,x", sympy.ZZ)
        dense_polys = [
            ring_yx.from_dict({(cy, bx): sympy.ZZ(v) for (bx, cy), v in qp.items()}).to_dense()
            for qp in q_polys
        ]

    num_q = len(q_polys)
    pairs = sorted(
        ((a_idx, b_idx) for a_idx in range(num_q) for b_idx in range(a_idx + 1, num_q)),
        key=lambda ab: (ab[0] + ab[1], ab[1]),
    )[:max_pairs]
    for a_idx, b_idx in pairs:
        try:
            if use_c:
                coeffs_x = resultant_y_c(q_polys[a_idx], q_polys[b_idx])
                if len(coeffs_x) <= 1:
                    continue
            else:
                da = dense_polys[a_idx]
                db = dense_polys[b_idx]
                if len(da) <= 1 and len(db) <= 1:
                    continue
                res_dense = dmp_resultant(da, db, 1, sympy.ZZ)
                if not res_dense or len(res_dense) <= 1:
                    continue
                coeffs_x = [int(c) for c in reversed(res_dense)]
        except Exception:
            continue

        roots_x = find_small_integer_roots(coeffs_x, X)
        for k_cand in roots_x:
            if k_cand <= 0:
                continue
            for q_dict in (q_polys[a_idx], q_polys[b_idx]):
                y_acc: dict[int, int] = {}
                k_pows: dict[int, int] = {0: 1}
                for (bx, cy), v in q_dict.items():
                    kp = k_pows.get(bx)
                    if kp is None:
                        kp = pow(k_cand, bx)
                        k_pows[bx] = kp
                    y_acc[cy] = y_acc.get(cy, 0) + v * kp
                max_y = max((cy for cy, val in y_acc.items() if val != 0), default=0)
                if max_y <= 0:
                    continue
                coeffs_y = [y_acc.get(cy, 0) for cy in range(max_y + 1)]
                roots_y = find_small_integer_roots(coeffs_y, Y)
                for y_cand in roots_y:
                    checked = _check_ks_candidate(n, e, k_cand, s_offset + y_cand)
                    if checked is not None:
                        return checked[0], checked[1], (a_idx, b_idx)
    return None, None, None


def boneh_durfee_factor(
    n: int,
    e: int,
    delta_bound: float,
    m: int = 5,
    k_mins: list[int] | None = None,
    use_hillclimb: bool = True,
    max_pairs: int = 4,
    use_native_resultant: bool = True,
    use_bkz_beta: int = 0,
    bkz_tours: int = 3,
    A_override: int | None = None,
    Y_override: int | None = None,
) -> dict[str, Any]:
    """Factor RSA N given public exponent e when secret d < N^delta_bound."""
    t_start = time.perf_counter()
    if k_mins is None:
        if use_hillclimb:
            k_mins = hill_climb_shift_profile(m, delta_bound, n.bit_length())["best_k_mins"]
        else:
            k_mins = []

    basis_info = build_unravelled_basis(
        n, e, delta_bound, m, k_mins, A_override=A_override, Y_override=Y_override
    )
    dim = basis_info["dim"]
    scales = basis_info["scales"]
    monoms = basis_info["monoms"]
    s_offset = (int(A_override) - (n + 1)) if A_override is not None else 0

    t_lll0 = time.perf_counter()
    if use_bkz_beta >= 4:
        reduced = bkz_reduce_fast(
            basis_info["rows"], beta=use_bkz_beta, max_tours=bkz_tours, delta=0.99
        )
    else:
        reduced = lll_reduce_fast(basis_info["rows"], delta=0.99)
    t_lll_ms = (time.perf_counter() - t_lll0) * 1000.0

    t_res0 = time.perf_counter()
    em_bits = m * e.bit_length()
    valid_u_polys: list[tuple[int, dict[tuple[int, int, int], int]]] = []
    for row_idx, row in enumerate(reduced[: min(8, dim)]):
        norm_bits = max((abs(v).bit_length() for v in row), default=0)
        if norm_bits <= em_bits + 8:
            u_po = {monoms[c]: row[c] // scales[c] for c in range(dim) if row[c] != 0}
            valid_u_polys.append((row_idx, u_po))

    if s_offset == 0:
        factor_found, d_found, pair_used = _try_extract_homogeneous_ux(n, e, valid_u_polys)
    else:
        factor_found, d_found, pair_used = None, None, None

    if factor_found is None:
        y_polys = [
            poly_xy_from_u(u_po)
            for _, u_po in valid_u_polys
            if any(c > 0 for _, _, c in u_po)
        ][:4]
        if len(y_polys) >= 2:
            factor_found, d_found, pair_used = _try_extract_factors(
                n,
                e,
                y_polys,
                basis_info["X"],
                basis_info["Y"],
                max_pairs=max_pairs,
                use_native_resultant=use_native_resultant,
                s_offset=s_offset,
            )

    t_res_ms = (time.perf_counter() - t_res0) * 1000.0
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "solved": factor_found is not None,
        "factor": factor_found,
        "d_found": d_found,
        "elapsed_ms": elapsed_ms,
        "t_lll_ms": t_lll_ms,
        "t_res_ms": t_res_ms,
        "m": m,
        "dim": dim,
        "k_mins": list(k_mins),
        "pair_used": pair_used,
    }
