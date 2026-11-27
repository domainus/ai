"""Track 1 (Standard RSA Non-Triangular & Tautology Barriers + High-Depth Breaks) &
Track 2 (Quotient-Ring Full-e CRT-RSA G_2 = g_p*g_q - h mod e^2 Breakthroughs).
"""

from __future__ import annotations

import math
import random
import time
from typing import Any

import sympy
from sympy.polys.domains import GF, ZZ
from sympy.polys.matrices import DomainMatrix

from research.factoring.boneh_durfee import (
    _check_ks_candidate,
    analytic_bd_k_mins,
    build_unravelled_basis,
    generate_small_d_rsa,
    hill_climb_shift_profile,
    mul_u_poly,
    poly_xy_from_u,
)
from research.factoring.coppersmith import coppersmith_high_bits, find_small_integer_roots
from research.factoring.mv_polytope import (
    ShiftCandidate,
    evaluate_subset_gram_slack,
    find_max_delta_mv_lp,
    int_pow_frac,
    is_poly_pair_independent_mod_p,
    mv_schur_gram_search,
    poly_mul_mv,
    poly_pow_mv,
    unimodular_tril_prereduce,
)
from research.factoring.math_utils import verify_factorization
from research.factoring.native_lll import bkz_gmp_c, lll_gmp_c
from research.factoring.native_resultant import NATIVE_RESULTANT_AVAILABLE, resultant_y_c
from research.factoring.polytope_discover import _mul_xy_poly, exact_log2_gram_volume
from research.factoring.unravel_solvers import generate_crt_rsa_full_e as _base_generate_crt_rsa_full_e

_MERSENNE_61 = (1 << 61) - 1


def _row_max_bits(row: list[int]) -> int:
    return max((abs(v).bit_length() for v in row if v), default=0)


# ---------------------------------------------------------------------------
# Track 1: Standard RSA Non-Triangular Equivalence, Tautology Trap & High-Depth
# ---------------------------------------------------------------------------


def _build_identical_xy_pools(
    n: int,
    e: int,
    X: int,
    Y: int,
    m: int,
) -> dict[str, Any]:
    """Build both unravelled and raw (x, y) shift pools using identical (n, e, X, Y)."""
    U = X * Y + 1
    A = n + 1
    e_pows = [pow(e, i) for i in range(m + 1)]

    # 1. Unravelled pool Z[u, x, y] / <x*y - (1 - u)>
    f_bar = {(1, 0, 0): 1, (0, 1, 0): A}
    fp = [{(0, 0, 0): 1}]
    for _ in range(m):
        fp.append(mul_u_poly(fp[-1], f_bar))

    u_polys: list[dict[tuple[int, int, int], int]] = []
    u_lbls: list[tuple[str, int, int, int]] = []
    for k in range(m + 1):
        for i in range(m - k + 1):
            u_lbls.append(("x", i, 0, k))
            u_polys.append({(a, b + i, c): v * e_pows[m - k] for (a, b, c), v in fp[k].items()})
    for j in range(1, m + 1):
        for k in range(j, m + 1):
            u_lbls.append(("y", 0, j, k))
            u_polys.append(mul_u_poly({(0, 0, j): e_pows[m - k]}, fp[k]))

    u_mons = sorted({mo for po in u_polys for mo in po}, key=lambda t: (t[2], t[0] + t[1], t[0], t[1]))
    up = [pow(U, i) for i in range(max((a for a, _, _ in u_mons), default=0) + 1)]
    xp = [pow(X, i) for i in range(max((b for _, b, _ in u_mons), default=0) + 1)]
    yp = [pow(Y, i) for i in range(max((c for _, _, c in u_mons), default=0) + 1)]
    u_sc = [up[a] * xp[b] * yp[c] for a, b, c in u_mons]
    u_idx = {mo: idx for idx, mo in enumerate(u_mons)}
    u_rows = [[0] * len(u_mons) for _ in u_polys]
    for r, po in enumerate(u_polys):
        for mo, val in po.items():
            u_rows[r][u_idx[mo]] = val * u_sc[u_idx[mo]]

    # 2. Raw non-unravelled (x, y) pool
    f_xy = {(0, 0): 1, (1, 0): A, (1, 1): 1}
    fxy_p = [{(0, 0): 1}]
    for _ in range(m):
        fxy_p.append(_mul_xy_poly(fxy_p[-1], f_xy))

    xy_polys: list[dict[tuple[int, int], int]] = []
    xy_lbls: list[tuple[str, int, int, int]] = []
    for k in range(m + 1):
        for i in range(m - k + 1):
            xy_lbls.append(("x", i, 0, k))
            xy_polys.append({(bx + i, cy): v * e_pows[m - k] for (bx, cy), v in fxy_p[k].items()})
    for j in range(1, m + 1):
        for k in range(j, m + 1):
            xy_lbls.append(("y", 0, j, k))
            xy_polys.append({(bx, cy + j): v * e_pows[m - k] for (bx, cy), v in fxy_p[k].items()})

    xy_mons = sorted({mo for po in xy_polys for mo in po}, key=lambda t: (t[0] + t[1], t[1], t[0]))
    xp2 = [pow(X, i) for i in range(max((b for b, _ in xy_mons), default=0) + 1)]
    yp2 = [pow(Y, i) for i in range(max((c for _, c in xy_mons), default=0) + 1)]
    xy_sc = [xp2[b] * yp2[c] for b, c in xy_mons]
    xy_idx = {mo: idx for idx, mo in enumerate(xy_mons)}
    xy_rows = [[0] * len(xy_mons) for _ in xy_polys]
    for r, po in enumerate(xy_polys):
        for mo, val in po.items():
            xy_rows[r][xy_idx[mo]] = val * xy_sc[xy_idx[mo]]

    return {
        "u_rows": u_rows,
        "u_lbls": u_lbls,
        "u_mons": u_mons,
        "xy_rows": xy_rows,
        "xy_lbls": xy_lbls,
        "xy_mons": xy_mons,
    }


def standard_rsa_nontri_equivalence_audit(
    m_values: tuple[int, ...] = (4, 5, 6),
    bits: int = 256,
    delta: float = 0.265,
    seed: int = 7001,
) -> dict[str, Any]:
    """Prove exact Gram-volume equivalence across HM_tri, BD_GP (r < c), HM_schur, and BD_schur,
    and show unimodular pure-x column cancellation strictly degrades volume margin.
    """
    rsa = generate_small_d_rsa(bits, delta, random.Random(seed))
    n, e = int(rsa["n"]), int(rsa["e"])
    n_bits = n.bit_length()
    Y = 2 * math.isqrt(n)

    rows_out: list[dict[str, Any]] = []
    max_diff_all = 0.0
    syz_worse_all = True

    for m in m_values:
        km = analytic_bd_k_mins(m, delta)
        b_tri = build_unravelled_basis(n, e, delta, m, km, Y_override=Y)
        X = int(b_tri["X"])
        em_log2 = m * math.log2(e)

        vol_tri, rk_tri = exact_log2_gram_volume(b_tri["rows"])
        dim_tri = int(b_tri["dim"])
        assert rk_tri == dim_tri
        hm_tri_slack = (em_log2 - vol_tri / dim_tri) / n_bits

        pools = _build_identical_xy_pools(n, e, X, Y, m)
        u_rows, u_lbls = pools["u_rows"], pools["u_lbls"]
        xy_rows, xy_lbls, xy_mons = pools["xy_rows"], pools["xy_lbls"], pools["xy_mons"]

        bd_gp_indices = [
            r for r, (knd, _, j, k) in enumerate(xy_lbls)
            if knd == "x" or (j <= len(km) and k >= km[j - 1])
        ]
        ev_bd_gp = evaluate_subset_gram_slack(xy_rows, bd_gp_indices, em_log2, n_bits)

        core_u = [r for r, lbl in enumerate(u_lbls) if lbl[0] == "x"]
        cand_u = [r for r, lbl in enumerate(u_lbls) if lbl[0] == "y"]
        init_u = [
            r for r, (knd, _, j, k) in enumerate(u_lbls)
            if knd == "y" and j <= len(km) and k >= km[j - 1]
        ]
        sc_u = mv_schur_gram_search(
            u_rows, core_u, cand_u, em_log2, n_bits, n_steps=80, seed=seed, init_cand_indices=init_u
        )

        core_xy = [r for r, lbl in enumerate(xy_lbls) if lbl[0] == "x"]
        cand_xy = [r for r, lbl in enumerate(xy_lbls) if lbl[0] == "y"]
        init_xy = [r for r in bd_gp_indices if xy_lbls[r][0] == "y"]
        sc_xy = mv_schur_gram_search(
            xy_rows, core_xy, cand_xy, em_log2, n_bits, n_steps=80, seed=seed, init_cand_indices=init_xy
        )

        # Unimodular pure-x column cancellation over ZZ: left nullspace of x-shifts on {y^0 x^b : b > 0}
        pure_x_cols = [idx for idx, (bx, cy) in enumerate(xy_mons) if cy == 0 and bx > 0]
        m_xt = [[ZZ(xy_rows[r][c]) for r in core_xy] for c in pure_x_cols]
        ker_x = DomainMatrix(m_xt, (len(pure_x_cols), len(core_xy)), ZZ).nullspace().to_Matrix()
        syz_rows: list[list[int]] = []
        n_cols_xy = len(xy_mons)
        for kr in range(ker_x.rows):
            comb = [0] * n_cols_xy
            for p_i, r_idx in enumerate(core_xy):
                cv = int(ker_x[kr, p_i])
                if cv:
                    src = xy_rows[r_idx]
                    for cc in range(n_cols_xy):
                        if src[cc]:
                            comb[cc] += cv * src[cc]
            if any(comb):
                syz_rows.append(comb)
        for r_idx in init_xy:
            syz_rows.append(xy_rows[r_idx])
        ev_syz = evaluate_subset_gram_slack(syz_rows, list(range(len(syz_rows))), em_log2, n_bits)

        diff = max(
            abs(hm_tri_slack - ev_bd_gp["asym_slack"]),
            abs(hm_tri_slack - sc_u["gram_asym_slack"]),
            abs(hm_tri_slack - sc_xy["gram_asym_slack"]),
        )
        max_diff_all = max(max_diff_all, diff)
        syz_worse = bool(ev_syz["asym_slack"] < hm_tri_slack - 1e-2)
        syz_worse_all = syz_worse_all and syz_worse

        rows_out.append({
            "m": m,
            "k_mins": km,
            "hm_tri_dim": f"{dim_tri}x{dim_tri}",
            "hm_tri_slack": float(hm_tri_slack),
            "bd_gp_dim": f"{ev_bd_gp['n_rows']}x{ev_bd_gp['n_cols']}",
            "bd_gp_slack": float(ev_bd_gp["asym_slack"]),
            "hm_schur_dim": f"{sc_u['n_rows']}x{sc_u['n_cols']}",
            "hm_schur_slack": float(sc_u["gram_asym_slack"]),
            "bd_schur_dim": f"{sc_xy['n_rows']}x{sc_xy['n_cols']}",
            "bd_schur_slack": float(sc_xy["gram_asym_slack"]),
            "syzygy_dim": f"{ev_syz['n_rows']}x{ev_syz['n_cols']}",
            "syzygy_col_cancel_slack": float(ev_syz["asym_slack"]),
            "max_equiv_diff": float(diff),
            "syzygy_worse": syz_worse,
        })

    return {
        "bits": bits,
        "delta": delta,
        "seed": seed,
        "rows": rows_out,
        "max_equiv_diff": float(max_diff_all),
        "syzygy_strictly_worse": syz_worse_all,
    }


def standard_rsa_dual_mod_tautology_audit(
    bits: int = 256,
    delta: float = 0.32,
    seed: int = 7001,
    te: int = 3,
    tn: int = 2,
) -> dict[str, Any]:
    """Audit the Dual-Modulus (e, N) + d Tautology Trap where LP predicts >0.35 but Jac rank == 1."""
    rsa = generate_small_d_rsa(bits, delta, random.Random(seed))
    n, e, d_t, k_t, s_t = (
        int(rsa["n"]),
        int(rsa["e"]),
        int(rsa["d"]),
        int(rsa["k"]),
        int(rsa["s"]),
    )
    u_t = -k_t * s_t
    assert e * d_t - (n + 1) * k_t + u_t - 1 == 0

    nodes = [
        (id_, ik, iu)
        for id_ in range(tn + 2)
        for ik in range(te + tn + 2)
        for iu in range(te + tn + 2)
        if id_ + ik + iu <= te + tn + 1
    ]
    node_set = set(nodes)
    shifts: list[ShiftCandidate] = []
    for id_, ik, iu in nodes:
        ce = max(0, te - ik)
        cn = max(0, tn - id_)
        deps: list[tuple[int, int, int]] = []
        if id_ > 0:
            deps.extend([(id_ - 1, ik, iu), (id_ - 1, ik + 1, iu), (id_ - 1, ik, iu + 1)])
        if ik > 0:
            deps.extend([(id_, ik - 1, iu), (id_, ik - 1, iu + 1)])
        if iu > 0:
            deps.append((id_, ik, iu - 1))
        if all(dp in node_set for dp in deps):
            shifts.append(
                ShiftCandidate(
                    (id_, ik, iu),
                    tuple(deps),
                    0.5 * iu + float(ce + cn),
                    float(id_ + ik + iu),
                )
            )
    lp = find_max_delta_mv_lp(nodes, shifts, float(te + tn), lo=0.0, hi=0.60, iters=24)

    active = sorted(lp["active_nodes"], key=lambda t: (t[0] + t[1] + t[2], t[0], t[1], t[2]))
    dim = len(active)
    ci = {v: i for i, v in enumerate(active)}
    c1 = pow(n + 1, -1, e)
    c2 = pow(e, -1, n)
    f1 = {(0, 1, 0): 1, (0, 0, 1): (-c1) % e, (0, 0, 0): c1 % e}
    f2 = {(1, 0, 0): 1, (0, 1, 0): (-c2) % n, (0, 0, 1): c2 % n, (0, 0, 0): (-c2) % n}

    D = int_pow_frac(n, delta + 0.002)
    K = D
    U = D * 2 * math.isqrt(n)
    f1p = [poly_pow_mv(f1, i, 3) for i in range(te + tn + 3)]
    f2p = [poly_pow_mv(f2, i, 3) for i in range(tn + 3)]
    sc_vec = [pow(D, a) * pow(K, b) * pow(U, c) for a, b, c in active]

    basis: list[list[int]] = []
    for id_, ik, iu in active:
        ce = max(0, te - ik)
        cn = max(0, tn - id_)
        sc = pow(e, ce) * pow(n, cn)
        po = poly_mul_mv(poly_mul_mv(f2p[id_], f1p[ik]), {(0, 0, iu): 1})
        row = [0] * dim
        for mon, val in po.items():
            idx = ci[mon]
            row[idx] = val * sc * sc_vec[idx]
        basis.append(row)

    rows = sorted(unimodular_tril_prereduce(basis), key=_row_max_bits)
    red = lll_gmp_c(rows, delta=0.99)
    W = pow(e, te) * pow(n, tn)
    short = [r for r in red if sum(abs(v) for v in r) < W]

    d_s, k_s, u_s = sympy.symbols("d k u")
    T_sym = sympy.Poly(e * d_s - (n + 1) * k_s + u_s - 1, d_s, k_s, u_s, domain="ZZ")
    P = _MERSENNE_61
    F = GF(P)
    taut_cnt = 0
    jac_rows: list[list[Any]] = []
    for r in short:
        po_d = {active[j]: r[j] // sc_vec[j] for j in range(dim) if r[j]}
        po_s = sympy.Poly.from_dict(po_d, d_s, k_s, u_s, domain="ZZ")
        _, rem = sympy.div(po_s, T_sym, domain="ZZ")
        if rem == 0:
            taut_cnt += 1
        df_d = sum(
            v * a * pow(d_t, a - 1, P) * pow(k_t, b, P) * pow(u_t, c, P)
            for (a, b, c), v in po_d.items() if a > 0
        ) % P
        df_k = sum(
            v * b * pow(d_t, a, P) * pow(k_t, b - 1, P) * pow(u_t, c, P)
            for (a, b, c), v in po_d.items() if b > 0
        ) % P
        df_u = sum(
            v * c * pow(d_t, a, P) * pow(k_t, b, P) * pow(u_t, c - 1, P)
            for (a, b, c), v in po_d.items() if c > 0
        ) % P
        jac_rows.append([F(df_d), F(df_k), F(df_u)])

    jac_rank = int(DomainMatrix(jac_rows, (len(jac_rows), 3), F).rank()) if jac_rows else 0
    frac = (taut_cnt / len(short)) if short else 0.0
    return {
        "bits": bits,
        "delta": delta,
        "te": te,
        "tn": tn,
        "lp_predicted_delta": float(lp["delta_max"]),
        "dim": dim,
        "short_vec_count": len(short),
        "tautology_divisible_count": taut_cnt,
        "tautology_divisible_frac": float(frac),
        "jacobian_rank": jac_rank,
        "expected_full_rank": 3,
        "is_tautology_trap": bool(lp["delta_max"] > 0.35 and len(short) > 0 and frac == 1.0 and jac_rank <= 1),
    }


def standard_rsa_high_depth_factor(
    n: int,
    e: int,
    delta_bound: float,
    m: int = 6,
    use_bkz: bool = False,
    beta: int = 20,
    max_tours: int = 2,
    k_mins: list[int] | None = None,
) -> dict[str, Any]:
    """High-depth Herrmann-May solver using exact univariate GCD in s to prevent root loss at m >= 6."""
    t_start = time.perf_counter()
    if k_mins is None:
        k_mins = hill_climb_shift_profile(m, delta_bound, n.bit_length())["best_k_mins"]

    basis_info = build_unravelled_basis(
        n, e, delta_bound, m, k_mins, Y_override=2 * math.isqrt(n)
    )
    dim = int(basis_info["dim"])
    scales = basis_info["scales"]
    monoms = basis_info["monoms"]

    t_lll0 = time.perf_counter()
    if use_bkz:
        reduced = bkz_gmp_c(basis_info["rows"], beta=beta, max_tours=max_tours, delta=0.99)
    else:
        reduced = lll_gmp_c(basis_info["rows"], delta=0.99)
    t_lll_ms = (time.perf_counter() - t_lll0) * 1000.0

    t_res0 = time.perf_counter()
    em_bits = m * e.bit_length()
    y_polys: list[dict[tuple[int, int], int]] = []
    for row in reduced[: min(10, dim)]:
        if _row_max_bits(row) <= em_bits + 12:
            u_po = {monoms[c]: row[c] // scales[c] for c in range(dim) if row[c] != 0}
            yp = poly_xy_from_u(u_po)
            if any(cy > 0 for _, cy in yp):
                y_polys.append(yp)
        if len(y_polys) >= 6:
            break

    s_sym = sympy.Symbol("s")
    factor_found: int | None = None
    d_found: int | None = None
    pairs = sorted(
        ((i, j) for i in range(len(y_polys)) for j in range(i + 1, len(y_polys))),
        key=lambda ij: (ij[0] + ij[1], ij[1]),
    )

    pairs_tried = 0
    for i, j in pairs:
        if not is_poly_pair_independent_mod_p(y_polys[i], y_polys[j], var_count=2):
            continue
        pairs_tried += 1
        if pairs_tried > 6:
            break
        if NATIVE_RESULTANT_AVAILABLE:
            coeffs_x = resultant_y_c(y_polys[i], y_polys[j])
        else:
            from research.factoring.mv_polytope import _resultant_bivar

            coeffs_x = _resultant_bivar(y_polys[i], y_polys[j])
        if len(coeffs_x) <= 1:
            continue

        roots_x = find_small_integer_roots(coeffs_x, basis_info["X"])
        for k_cand in roots_x:
            if k_cand <= 0:
                continue
            k_pows: dict[int, int] = {0: 1}
            sub_s: list[dict[int, int]] = []
            for qd in (y_polys[i], y_polys[j]):
                acc: dict[int, int] = {}
                for (bx, cy), v in qd.items():
                    kp = k_pows.get(bx)
                    if kp is None:
                        kp = pow(k_cand, bx)
                        k_pows[bx] = kp
                    acc[cy] = acc.get(cy, 0) + v * kp
                sub_s.append({cy: val for cy, val in acc.items() if val != 0})

            if not sub_s[0] or not sub_s[1]:
                continue
            pa_s = sympy.Poly.from_dict({(cy,): sympy.ZZ(v) for cy, v in sub_s[0].items()}, s_sym, domain="ZZ")
            pb_s = sympy.Poly.from_dict({(cy,): sympy.ZZ(v) for cy, v in sub_s[1].items()}, s_sym, domain="ZZ")
            g_s = sympy.gcd(pa_s, pb_s)

            s_cands: list[int] = []
            if g_s.degree() >= 1:
                for fac, _ in g_s.factor_list()[1]:
                    if fac.degree() == 1:
                        c1, c0 = [int(c) for c in fac.all_coeffs()]
                        if c1 != 0 and (-c0) % c1 == 0:
                            s_cands.append((-c0) // c1)
            else:
                for sd in sub_s:
                    my = max(sd)
                    if my >= 1:
                        s_cands.extend(find_small_integer_roots([sd.get(c, 0) for c in range(my + 1)], basis_info["Y"]))

            for s_cand in s_cands:
                checked = _check_ks_candidate(n, e, k_cand, s_cand)
                if checked is not None:
                    factor_found, d_found = checked
                    break
            if factor_found is not None:
                break
        if factor_found is not None:
            break

    t_res_ms = (time.perf_counter() - t_res0) * 1000.0
    fac = None
    if factor_found is not None:
        q_c = n // factor_found
        fac = {factor_found: 1, q_c: 1}
        if not verify_factorization(n, fac):
            fac = None

    return {
        "solved": fac is not None,
        "factors": fac,
        "d_found": d_found if fac is not None else None,
        "m": m,
        "dim": dim,
        "k_mins": list(k_mins),
        "use_bkz": use_bkz,
        "beta": beta if use_bkz else 0,
        "lll_ms": t_lll_ms,
        "res_ms": t_res_ms,
        "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Track 2: Full-e (alpha = 1.0) Quotient-Ring CRT-RSA G_2 = g_p*g_q - h mod e^2
# ---------------------------------------------------------------------------


def generate_crt_rsa_full_e(
    bits: int = 512,
    delta: float = 0.020,
    beta_p: float = 0.40,
    seed: int = 7001,
) -> dict[str, Any]:
    """Generate full-e (alpha ~ 1.0) CRT-RSA instance with `beta_p` MSB leakage on prime p."""
    inst = _base_generate_crt_rsa_full_e(bits=bits, delta=delta, seed=seed)
    n, p, q, k, l = inst["n"], inst["p"], inst["q"], inst["k"], inst["l"]
    p_bits = p.bit_length()
    known_bits = round(p_bits * float(beta_p))
    u_bits = max(1, p_bits - known_bits)
    p_high = (p >> u_bits) << u_bits
    p0 = p_high + (1 << (u_bits - 1))
    q0 = n // p0
    D0 = n - p0 * q0
    xp = p - p0
    xq = q - q0
    return {
        **inst,
        "beta_p": float(beta_p),
        "known_bits": known_bits,
        "u_bits": u_bits,
        "p_high": p_high,
        "p0": p0,
        "q0": q0,
        "D0": D0,
        "xp": xp,
        "xq": xq,
        "up": k * xp,
        "uq": l * xq,
    }


def coppersmith_p_solo_baseline(
    n: int,
    p_high: int,
    u_bits: int,
    m: int = 5,
    t: int = 5,
) -> dict[str, Any]:
    """Run solo Howgrave-Graham univariate Coppersmith attack on p_high."""
    res = coppersmith_high_bits(n, p_high, u_bits, m=m, t=t, centered=True)
    return {
        "solved": bool(res["solved"]),
        "factor": res["factor"],
        "elapsed_ms": float(res["elapsed_ms"]),
    }


def crt_quotient_g2_asymptotic(alpha: float = 1.0, beta_p: float = 0.0) -> float:
    """Exact closed-form asymptotic threshold (5 - 4*alpha + 2*beta_p) / 14."""
    return max(0.0, (5.0 - 4.0 * float(alpha) + 2.0 * float(beta_p)) / 14.0)


def crt_quotient_g2_bound(
    m: int,
    alpha: float = 1.0,
    beta_p: float = 0.0,
) -> dict[str, Any]:
    """Exact finite-m lattice bound on Quotient-Ring M_m (dim = (m + 1)^3)."""
    monoms = [
        (a, b, c, d)
        for a in range(m + 1)
        for b in range(m + 1)
        if min(a, b) == 0
        for c in range(m + 1 - a)
        for d in range(m + 1 - b)
    ]
    dim = len(monoms)
    sum_ab = sum(a + b for a, b, _, _ in monoms)
    sum_cd = sum(c + d for _, _, c, d in monoms)
    sum_tot = sum_ab + sum_cd
    num = 0.5 * sum_cd + 0.5 * float(beta_p) * sum_ab - (2 * sum_tot - 2 * m * dim) * float(alpha)
    delta_max = max(0.0, num / sum_tot) if sum_tot > 0 else 0.0
    return {
        "m": m,
        "dim": dim,
        "alpha": float(alpha),
        "beta_p": float(beta_p),
        "delta_max": float(delta_max),
        "asymptotic": crt_quotient_g2_asymptotic(alpha, beta_p),
        "sum_ab": sum_ab,
        "sum_cd": sum_cd,
        "w_exp": 2 * m,
    }


def mul_quot_h(
    p1: dict[tuple[int, int, int, int], int],
    p2: dict[tuple[int, int, int, int], int],
    p0: int,
    q0: int,
    D0: int,
) -> dict[tuple[int, int, int, int], int]:
    """Multiply two polynomials in Z[u_p, u_q, k, l] / <u_p*u_q + p0*k*u_q + q0*l*u_p - D0*k*l>."""
    out: dict[tuple[int, int, int, int], int] = {}
    for (a1, b1, c1, d1), v1 in p1.items():
        if v1 == 0:
            continue
        for (a2, b2, c2, d2), v2 in p2.items():
            if v2 == 0:
                continue
            key = (a1 + a2, b1 + b2, c1 + c2, d1 + d2)
            out[key] = out.get(key, 0) + v1 * v2
    while True:
        bad = [k for k, v in out.items() if v != 0 and k[0] > 0 and k[1] > 0]
        if not bad:
            break
        nxt = {k: v for k, v in out.items() if v != 0 and (k[0] == 0 or k[1] == 0)}
        for a, b, c, d in bad:
            v = out[(a, b, c, d)]
            for dk, dv in (
                ((a - 1, b, c + 1, d), -p0 * v),
                ((a, b - 1, c, d + 1), -q0 * v),
                ((a - 1, b - 1, c + 1, d + 1), D0 * v),
            ):
                nxt[dk] = nxt.get(dk, 0) + dv
        out = nxt
    return {k: v for k, v in out.items() if v != 0}


def build_crt_quotient_g2_basis(
    n: int,
    e: int,
    p_high: int,
    u_bits: int,
    delta_bound: float,
    m: int = 2,
) -> dict[str, Any]:
    """Build strictly lower-triangular (m+1)^3 Quotient-Ring CRT-RSA G_2 lattice basis."""
    p0 = p_high + (1 << (u_bits - 1)) if u_bits >= 1 else p_high
    q0 = n // p0
    D0 = n - p0 * q0

    xp_max = (1 << max(0, u_bits - 1)) + 2
    xq_max = max(4, (q0 * xp_max) // max(1, p0) + 4)
    d_max = int_pow_frac(n, delta_bound + 0.002)
    k_max = max(4, (e * d_max) // max(1, p0 - 1) + 4)
    l_max = max(4, (e * d_max) // max(1, q0 - 1) + 4)
    Up = k_max * xp_max
    Uq = l_max * xq_max

    gp = {(0, 0, 0, 0): 1, (1, 0, 0, 0): 1, (0, 0, 1, 0): p0 - 1}
    gq = {(0, 0, 0, 0): 1, (0, 1, 0, 0): 1, (0, 0, 0, 1): q0 - 1}
    G2 = {
        (0, 0, 0, 0): 1,
        (1, 0, 0, 0): 1,
        (0, 1, 0, 0): 1,
        (0, 0, 1, 0): p0 - 1,
        (0, 0, 0, 1): q0 - 1,
        (0, 0, 1, 1): n - p0 - q0 + 1,
        (1, 0, 0, 1): -1,
        (0, 1, 1, 0): -1,
    }

    gp_p = [{(0, 0, 0, 0): 1}]
    gq_p = [{(0, 0, 0, 0): 1}]
    G2_p = [{(0, 0, 0, 0): 1}]
    for _ in range(m):
        gp_p.append(mul_quot_h(gp_p[-1], gp, p0, q0, D0))
        gq_p.append(mul_quot_h(gq_p[-1], gq, p0, q0, D0))
        G2_p.append(mul_quot_h(G2_p[-1], G2, p0, q0, D0))

    monoms = sorted(
        [
            (a, b, c, d)
            for a in range(m + 1)
            for b in range(m + 1)
            if min(a, b) == 0
            for c in range(m + 1 - a)
            for d in range(m + 1 - b)
        ],
        key=lambda t: (-(t[0] + t[1] + t[2] + t[3]), -(t[2] + t[3]), -t[0]),
    )
    dim = len(monoms)
    col_idx = {mo: i for i, mo in enumerate(monoms)}
    up_p = [pow(Up, i) for i in range(m + 1)]
    uq_p = [pow(Uq, i) for i in range(m + 1)]
    kp_p = [pow(k_max, i) for i in range(m + 1)]
    lp_p = [pow(l_max, i) for i in range(m + 1)]
    scales = [up_p[a] * uq_p[b] * kp_p[c] * lp_p[d] for a, b, c, d in monoms]
    e_pows = [pow(e, i) for i in range(2 * m + 1)]

    basis: list[list[int]] = []
    for a, b, c, d in monoms:
        r1 = m - (a + c)
        r2 = m - (b + d)
        i2 = min(r1, r2)
        i1 = r1 - i2
        j1 = r2 - i2
        ce = a + b + c + d
        base_poly = mul_quot_h(mul_quot_h(G2_p[i2], gp_p[i1], p0, q0, D0), gq_p[j1], p0, q0, D0)
        sh_poly = mul_quot_h({(a, b, c, d): e_pows[ce]}, base_poly, p0, q0, D0)
        row = [0] * dim
        for mo, v in sh_poly.items():
            idx = col_idx[mo]
            row[idx] = v * scales[idx]
        basis.append(row)

    return {
        "rows": basis,
        "monoms": monoms,
        "col_idx": col_idx,
        "scales": scales,
        "dim": dim,
        "p0": p0,
        "q0": q0,
        "D0": D0,
        "Up": Up,
        "Uq": Uq,
        "k_max": k_max,
        "l_max": l_max,
        "W": pow(e, 2 * m),
        "gp": gp,
        "gq": gq,
        "G2": G2,
    }


def _rational_reconstruct(a: int, m: int) -> tuple[int, int] | None:
    """Extended-Euclid rational reconstruction for a mod m with |num|, den <= sqrt(m/2)."""
    a %= m
    if a == 0:
        return (0, 1)
    r0, r1 = m, a
    t0, t1 = 0, 1
    bound = math.isqrt(m // 2)
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 < 0:
        r1, t1 = -r1, -t1
    if t1 > 0 and t1 <= bound and math.gcd(abs(r1), t1) == 1:
        return (r1, t1)
    return None


def _solve_int_quadratic_2d(poly: dict[tuple[int, int], int], x_val: int) -> list[int]:
    """Solve exact integer roots y of bivariate polynomial poly(x_val, y) = 0 (deg_y <= 2)."""
    xp_map: dict[int, int] = {0: 1}
    c0, c1, c2 = 0, 0, 0
    for (ax, by), val in poly.items():
        xp = xp_map.get(ax)
        if xp is None:
            xp = pow(x_val, ax)
            xp_map[ax] = xp
        term = val * xp
        if by == 0:
            c0 += term
        elif by == 1:
            c1 += term
        elif by == 2:
            c2 += term
    if c2 == 0:
        if c1 != 0 and (-c0) % c1 == 0:
            return [(-c0) // c1]
        return []
    disc = c1 * c1 - 4 * c2 * c0
    if disc < 0:
        return []
    sq = math.isqrt(disc)
    if sq * sq != disc:
        return []
    roots: list[int] = []
    denom = 2 * c2
    for num in (-c1 - sq, -c1 + sq):
        if num % denom == 0:
            r = num // denom
            if r not in roots:
                roots.append(r)
    return roots


def _crt_rref_linear_eliminate(
    short_int: list[list[int]],
    col_idx: dict[tuple[int, int, int, int], int],
    dim: int,
    max_primes: int = 80,
) -> tuple[list[list[tuple[int, int]]] | None, int]:
    """Blindly extract exact k, l, k*l linear expressions in (u_p, u_q, 1) via multi-modular CRT RREF."""
    target_pivs = [col_idx[(0, 0, 1, 0)], col_idx[(0, 0, 0, 1)], col_idx[(0, 0, 1, 1)]]
    tail_cols = [col_idx[(1, 0, 0, 0)], col_idx[(0, 1, 0, 0)], col_idx[(0, 0, 0, 0)]]

    # Sanity guard: tail columns must be the rightmost columns so RREF clears all other columns
    assert tail_cols == [dim - 3, dim - 2, dim - 1]

    M = 1
    acc = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    prev_recs: list[list[tuple[int, int]]] | None = None
    p_cur = _MERSENNE_61
    used = 0

    for step in range(1, max_primes + 1):
        P = p_cur if step == 1 else int(sympy.prevprime(p_cur))
        p_cur = P
        F = GF(P)
        mat = [[F(v % P) for v in row] for row in short_int]
        rref_dm, pivs = DomainMatrix(mat, (len(mat), dim), F).rref()
        piv_map = {pv: ri for ri, pv in enumerate(pivs)}
        if not all(tp in piv_map for tp in target_pivs):
            continue

        rref_l = rref_dm.to_list()
        # Verify pivot rows have zero coefficients in tail-adjacent non-tail columns >= min_piv (impossible in RREF except pivot itself)
        used += 1
        inv_m = pow(M % P, -1, P) if M > 1 else 1
        for ti, tp in enumerate(target_pivs):
            ri = piv_map[tp]
            for ci_t, tc in enumerate(tail_cols):
                vp = int(rref_l[ri][tc])
                if M == 1:
                    acc[ti][ci_t] = vp
                else:
                    diff = (vp - acc[ti][ci_t]) % P
                    acc[ti][ci_t] += M * ((diff * inv_m) % P)
        M *= P

        if used >= 4 and (used & 1) == 0:
            recs = [[_rational_reconstruct(acc[ti][ci_t], M) for ci_t in range(3)] for ti in range(3)]
            if all(entry is not None for row in recs for entry in row):
                typed_recs = [[entry for entry in row if entry is not None] for row in recs]
                if typed_recs == prev_recs:
                    return typed_recs, used
                prev_recs = typed_recs

    return prev_recs, used


def _clear_rat_row(row_pairs: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    """Given relation piv + sum(c_i * t_i) = 0, return (D, coef_up, coef_uq, coef_1) for D*piv = ..."""
    D = 1
    for _, den in row_pairs:
        D = math.lcm(D, den)
    coeffs = [-(num * (D // den)) for num, den in row_pairs]
    return D, coeffs[0], coeffs[1], coeffs[2]


def _extract_factors_from_linear_rel(
    n: int,
    p0: int,
    q0: int,
    D0: int,
    up_bound: int,
    rel_k: tuple[int, int, int, int],
    rel_l: tuple[int, int, int, int],
    rel_kl: tuple[int, int, int, int],
) -> dict[int, int] | None:
    """Substitute blind linear k(u_p, u_q), l(u_p, u_q), kl(u_p, u_q) into h=0 and resultant-solve."""
    Dk, A1, A2, A0 = rel_k
    Dl, B1, B2, B0 = rel_l
    Dkl, C1, C2, C0 = rel_kl

    # Q_A: Dkl * (A1*up + A2*uq + A0)*(B1*up + B2*uq + B0) - Dk*Dl*(C1*up + C2*uq + C0) = 0
    qa: dict[tuple[int, int], int] = {
        (2, 0): Dkl * A1 * B1,
        (0, 2): Dkl * A2 * B2,
        (1, 1): Dkl * (A1 * B2 + A2 * B1),
        (1, 0): Dkl * (A1 * B0 + A0 * B1) - Dk * Dl * C1,
        (0, 1): Dkl * (A2 * B0 + A0 * B2) - Dk * Dl * C2,
        (0, 0): Dkl * A0 * B0 - Dk * Dl * C0,
    }
    qa = {key: v for key, v in qa.items() if v != 0}

    # Q_B: M * h(u_p, u_q, k, l) = M*up*uq + p0*uq*(M*k) + q0*up*(M*l) - D0*(M*kl) = 0
    M = math.lcm(Dk, Dl, Dkl)
    mk = M // Dk
    ml = M // Dl
    mkl = M // Dkl
    qb: dict[tuple[int, int], int] = {
        (1, 1): M,
        (1, 0): p0 * mk * A1 - D0 * mkl * C1 + q0 * ml * B0,
        (0, 1): q0 * ml * B2 - D0 * mkl * C2 + p0 * mk * A0,
        (0, 2): q0 * ml * B2 * 0 + p0 * mk * A2,  # wait: double-check terms carefully below!
    }
    # Recompute Q_B term-by-term cleanly:
    # M*up*uq + p0*mk*uq*(A1*up + A2*uq + A0) + q0*ml*up*(B1*up + B2*uq + B0) - D0*mkl*(C1*up + C2*uq + C0)
    qb = {
        (1, 1): M + p0 * mk * A1 + q0 * ml * B2,
        (0, 2): p0 * mk * A2,
        (2, 0): q0 * ml * B1,
        (0, 1): p0 * mk * A0 - D0 * mkl * C2,
        (1, 0): q0 * ml * B0 - D0 * mkl * C1,
        (0, 0): -D0 * mkl * C0,
    }
    qb = {key: v for key, v in qb.items() if v != 0}

    if NATIVE_RESULTANT_AVAILABLE:
        res_up = resultant_y_c(qa, qb)
    else:
        from research.factoring.mv_polytope import _resultant_bivar

        res_up = _resultant_bivar(qa, qb)
    if len(res_up) <= 1:
        return None

    up_sym = sympy.Symbol("u_p")
    res_poly = sympy.Poly.from_dict({(i,): sympy.ZZ(c) for i, c in enumerate(res_up) if c}, up_sym, domain="ZZ")
    cands_up: list[int] = []
    for fac, _ in res_poly.factor_list()[1]:
        if fac.degree() == 1:
            c1, c0 = [int(c) for c in fac.all_coeffs()]
            if c1 != 0 and (-c0) % c1 == 0:
                val = (-c0) // c1
                if val not in cands_up:
                    cands_up.append(val)
    for r in find_small_integer_roots(res_up, up_bound):
        if r not in cands_up:
            cands_up.append(r)

    for up_c in cands_up:
        uq_cands = _solve_int_quadratic_2d(qa, up_c)
        if not uq_cands:
            uq_cands = _solve_int_quadratic_2d(qb, up_c)
        for uq_c in uq_cands:
            k_num = A1 * up_c + A2 * uq_c + A0
            if k_num <= 0 or k_num % Dk != 0:
                continue
            k_c = k_num // Dk
            if up_c % k_c != 0:
                continue
            xp_c = up_c // k_c
            p_c = p0 + xp_c
            if 1 < p_c < n and n % p_c == 0:
                q_c = n // p_c
                fac = {p_c: 1, q_c: 1}
                if verify_factorization(n, fac):
                    return fac
    return None


def crt_full_e_quotient_g2_factor(
    n: int,
    e: int,
    p_high: int,
    u_bits: int,
    delta_bound: float,
    m: int = 2,
    use_bkz: bool = False,
    beta: int = 16,
) -> dict[str, Any]:
    """Factor full-e CRT-RSA in the Double-Impossible Zone via Quotient-Ring G_2 = g_p*g_q - h mod e^2."""
    t_start = time.perf_counter()
    b = build_crt_quotient_g2_basis(n, e, p_high, u_bits, delta_bound, m=m)
    dim = int(b["dim"])
    scales = b["scales"]
    col_idx = b["col_idx"]
    W = int(b["W"])

    pre = unimodular_tril_prereduce(b["rows"])
    rows = sorted(pre, key=_row_max_bits)

    t_lll0 = time.perf_counter()
    if use_bkz:
        red = bkz_gmp_c(rows, beta=beta, max_tours=2, delta=0.99)
    else:
        red = lll_gmp_c(rows, delta=0.99)
    t_lll_ms = (time.perf_counter() - t_lll0) * 1000.0

    t_ext0 = time.perf_counter()
    short_int = [
        [r[j] // scales[j] for j in range(dim)]
        for r in red
        if sum(abs(v) for v in r) < W
    ]

    recs, crt_primes = _crt_rref_linear_eliminate(short_int, col_idx, dim)
    fac: dict[int, int] | None = None
    rref_ok = recs is not None
    rels_out: dict[str, Any] | None = None

    if recs is not None:
        rel_k = _clear_rat_row(recs[0])
        rel_l = _clear_rat_row(recs[1])
        rel_kl = _clear_rat_row(recs[2])
        rels_out = {"k": recs[0], "l": recs[1], "kl": recs[2]}
        fac = _extract_factors_from_linear_rel(
            n, b["p0"], b["q0"], b["D0"], b["Up"], rel_k, rel_l, rel_kl
        )

    t_ext_ms = (time.perf_counter() - t_ext0) * 1000.0
    return {
        "solved": fac is not None,
        "factors": fac,
        "m": m,
        "dim": dim,
        "short_vecs_used": len(short_int),
        "rref_linear_extracted": rref_ok,
        "crt_primes_used": crt_primes,
        "rref_relations": rels_out,
        "lll_ms": t_lll_ms,
        "extract_ms": t_ext_ms,
        "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
    }
