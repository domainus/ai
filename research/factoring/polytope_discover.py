"""Automated shift-polytope LP prover, non-triangular sublattice search, & open Coppersmith frontiers."""

from __future__ import annotations

import math
import random
import time
from typing import Any

import numpy as np
import scipy.optimize as opt
import sympy

from research.factoring.boneh_durfee import (
    _try_extract_factors,
    boneh_durfee_factor,
    build_unravelled_basis,
    is_valid_k_mins,
    mul_u_poly,
)
from research.factoring.coppersmith import find_small_integer_roots
from research.factoring.lll_bigint import bkz_reduce_fast, lll_reduce_fast
from research.factoring.math_utils import generate_balanced_semiprime, verify_factorization
from research.factoring.native_resultant import NATIVE_RESULTANT_AVAILABLE, resultant_y_c


# ---------------------------------------------------------------------------
# 1. Generalized shift-profile scorer & hill-climber (arbitrary delta, eta)
# ---------------------------------------------------------------------------


def analytic_general_k_mins(m: int, delta: float, eta: float) -> list[int]:
    """Analytic threshold k_min(j) = ceil(eta * j / (1 - delta - eta))."""
    denom = 1.0 - delta - eta
    if denom <= 1e-6:
        return []
    alpha = eta / denom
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


def score_general_bd_profile(
    m: int,
    delta: float,
    eta: float,
    n_bits: int,
    k_mins: list[int],
) -> dict[str, Any]:
    """Score triangular staircase `k_mins` for |x| < N^delta, |y| < N^eta mod e ~ N."""
    if not is_valid_k_mins(k_mins, m):
        raise ValueError(f"Invalid k_mins={k_mins} for m={m}")

    total_exp = 0.0
    dim = 0
    slope_k = delta + eta - 1.0
    for k in range(m + 1):
        for i in range(m - k + 1):
            total_exp += m + delta * i + slope_k * k
            dim += 1
    for j_idx, km in enumerate(k_mins, start=1):
        for k in range(km, m + 1):
            total_exp += m + eta * j_idx + slope_k * k
            dim += 1

    avg_exp = total_exp / dim
    asymptotic_slack = m - avg_exp
    hermite_penalty = (0.032 * dim + 0.5 * math.log2(max(dim, 2))) / max(1, n_bits)
    finite_slack = asymptotic_slack - hermite_penalty
    return {
        "m": m,
        "delta": delta,
        "eta": eta,
        "n_bits": n_bits,
        "k_mins": list(k_mins),
        "dim": dim,
        "avg_exp": avg_exp,
        "asymptotic_slack": asymptotic_slack,
        "finite_slack": finite_slack,
    }


def hill_climb_general_bd(
    m: int,
    delta: float,
    eta: float = 0.5,
    n_bits: int = 512,
) -> dict[str, Any]:
    """Steepest-ascent staircase hill-climber for general (delta, eta) Boneh-Durfee."""
    cur: list[int] = []
    cur_eval = score_general_bd_profile(m, delta, eta, n_bits, cur)

    def _neighbors(prof: list[int]) -> list[list[int]]:
        cands: list[list[int]] = []
        start_k = (prof[-1] + 1) if prof else 1
        for k_new in range(start_k, m + 1):
            cands.append(prof + [k_new])
        if prof:
            cands.append(prof[:-1])
        for idx, val in enumerate(prof):
            lo = (prof[idx - 1] + 1) if idx > 0 else 1
            hi = (prof[idx + 1] - 1) if idx + 1 < len(prof) else m
            if val - 1 >= lo:
                nxt = prof[:]
                nxt[idx] = val - 1
                cands.append(nxt)
            if val + 1 <= hi:
                nxt = prof[:]
                nxt[idx] = val + 1
                cands.append(nxt)
        return cands

    seen: set[tuple[int, ...]] = {tuple(cur)}
    while True:
        best_ev: dict[str, Any] | None = None
        for cand in _neighbors(cur):
            t_key = tuple(cand)
            if t_key in seen:
                continue
            seen.add(t_key)
            ev = score_general_bd_profile(m, delta, eta, n_bits, cand)
            better = (ev["finite_slack"] > cur_eval["finite_slack"] + 1e-6) or (
                abs(ev["finite_slack"] - cur_eval["finite_slack"]) <= 1e-6
                and ev["dim"] < cur_eval["dim"]
            )
            if better and (
                best_ev is None or ev["finite_slack"] > best_ev["finite_slack"] + 1e-6
            ):
                best_ev = ev
        if best_ev is None:
            break
        cur_eval = best_ev
        cur = cur_eval["k_mins"]

    return {
        "best_k_mins": cur,
        "best_eval": cur_eval,
        "analytic_k_mins": analytic_general_k_mins(m, delta, eta),
        "asymptotic_limit": max(0.0, 1.0 - math.sqrt(max(0.0, eta))),
    }


# ---------------------------------------------------------------------------
# 2. Continuous Newton-polytope LP upper-bound prover (SciPy HiGHS)
# ---------------------------------------------------------------------------


def _mul_xy_poly(
    p1: dict[tuple[int, int], int],
    p2: dict[tuple[int, int], int],
) -> dict[tuple[int, int], int]:
    out: dict[tuple[int, int], int] = {}
    for (ax, ay), av in p1.items():
        if av == 0:
            continue
        for (bx, by), bv in p2.items():
            if bv == 0:
                continue
            k = (ax + bx, ay + by)
            out[k] = out.get(k, 0) + av * bv
    return {k: v for k, v in out.items() if v != 0}


def _candidate_shift_supports(
    m: int,
    use_unravel: bool = True,
) -> tuple[list[dict[str, Any]], list[tuple[int, ...]]]:
    """Enumerate all candidate x- and y-shift polynomials up to depth m and their monomial sets."""
    A_dummy = 17  # Odd non-degenerate constant avoids accidental cancellation
    shifts: list[dict[str, Any]] = []
    if use_unravel:
        f_bar = {(1, 0, 0): 1, (0, 1, 0): A_dummy}
        f_pows = [{(0, 0, 0): 1}]
        for _ in range(m):
            f_pows.append(mul_u_poly(f_pows[-1], f_bar))
        for k in range(m + 1):
            for i in range(m - k + 1):
                po = {(a, b + i, c): v for (a, b, c), v in f_pows[k].items()}
                shifts.append({"kind": "x", "i": i, "j": 0, "k": k, "poly": po})
        for j in range(1, m + 1):
            for k in range(0, m + 1):
                po = mul_u_poly({(0, 0, j): 1}, f_pows[k])
                shifts.append({"kind": "y", "i": 0, "j": j, "k": k, "poly": po})
    else:
        f_xy = {(0, 0): 1, (1, 0): A_dummy, (1, 1): 1}
        f_pows_xy = [{(0, 0): 1}]
        for _ in range(m):
            f_pows_xy.append(_mul_xy_poly(f_pows_xy[-1], f_xy))
        for k in range(m + 1):
            for i in range(m - k + 1):
                po = {(bx + i, cy): v for (bx, cy), v in f_pows_xy[k].items()}
                shifts.append({"kind": "x", "i": i, "j": 0, "k": k, "poly": po})
        for j in range(1, m + 1):
            for k in range(0, m + 1):
                po = {(bx, cy + j): v for (bx, cy), v in f_pows_xy[k].items()}
                shifts.append({"kind": "y", "i": 0, "j": j, "k": k, "poly": po})

    monoms = sorted({mon for sh in shifts for mon in sh["poly"]})
    return shifts, monoms


def solve_shift_polytope_lp(
    m: int,
    delta: float,
    eta: float = 0.5,
    use_unravel: bool = True,
) -> dict[str, Any]:
    """Test continuous shift-polytope feasibility via HiGHS LP over w_p in [0,1], z_v >= w_p."""
    shifts, monoms = _candidate_shift_supports(m, use_unravel=use_unravel)
    mon_idx = {mon: idx for idx, mon in enumerate(monoms)}
    n_p = len(shifts)
    n_m = len(monoms)

    # Objective to minimize: sum scale(v)*z_v - sum k_p*w_p  (negative => positive slack!)
    c_vec = np.zeros(n_p + n_m, dtype=float)
    for p_i, sh in enumerate(shifts):
        c_vec[p_i] = -float(sh["k"])
    for m_i, mon in enumerate(monoms):
        if use_unravel:
            a, b, c = mon
            scale_exp = a * (delta + eta) + b * delta + c * eta
        else:
            b, c = mon
            scale_exp = b * delta + c * eta
        c_vec[n_p + m_i] = float(scale_exp)

    # Constraints:
    # 1) For each (p_i, mon in poly): w_{p_i} - z_{mon} <= 0
    # 2) Normalization: -sum_{p} w_p <= -1.0  (i.e. sum w_p >= 1)
    edge_pairs = [
        (p_i, mon_idx[mon])
        for p_i, sh in enumerate(shifts)
        for mon in sh["poly"]
    ]
    from scipy.sparse import coo_matrix

    rows_idx: list[int] = []
    cols_idx: list[int] = []
    vals: list[float] = []
    for r_i, (p_i, m_i) in enumerate(edge_pairs):
        rows_idx.extend([r_i, r_i])
        cols_idx.extend([p_i, n_p + m_i])
        vals.extend([1.0, -1.0])
    norm_row = len(edge_pairs)
    for p_i in range(n_p):
        rows_idx.append(norm_row)
        cols_idx.append(p_i)
        vals.append(-1.0)

    A_ub = coo_matrix((vals, (rows_idx, cols_idx)), shape=(norm_row + 1, n_p + n_m)).tocsc()
    b_ub = np.zeros(norm_row + 1, dtype=float)
    b_ub[norm_row] = -1.0

    res = opt.linprog(c=c_vec, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")
    if not res.success:
        return {"feasible": False, "slack": -1.0, "n_shifts": n_p, "n_monoms": n_m}

    slack = -float(res.fun)
    w_sol = res.x[:n_p]
    active_y = [
        (sh["j"], sh["k"], float(w_sol[i]))
        for i, sh in enumerate(shifts)
        if sh["kind"] == "y" and w_sol[i] > 1e-4
    ]
    return {
        "feasible": slack > 1e-6,
        "slack": slack,
        "n_shifts": n_p,
        "n_monoms": n_m,
        "active_y_count": len(active_y),
        "active_y_sample": active_y[:16],
    }


def lp_max_delta(m: int, eta: float = 0.5, use_unravel: bool = True) -> float:
    """Binary search maximum continuous LP-feasible delta at lattice depth m."""
    lo, hi = 0.15, max(0.20, 1.0 - eta)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if solve_shift_polytope_lp(m, mid, eta=eta, use_unravel=use_unravel)["feasible"]:
            lo = mid
        else:
            hi = mid
    return round(lo, 6)


# ---------------------------------------------------------------------------
# 3. Exact Log-Gram Volume & Discrete Non-Triangular Sublattice Search
# ---------------------------------------------------------------------------


def _rows_to_normalized_matrix(rows: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Normalize giant-int rows B = diag(2^shifts) * M so float64 SVD never overflows."""
    if not rows:
        return np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
    n_r = len(rows)
    n_c = len(rows[0])
    mat = np.zeros((n_r, n_c), dtype=np.float64)
    shifts = np.zeros(n_r, dtype=np.float64)
    for i, r in enumerate(rows):
        mb = max((abs(v).bit_length() for v in r), default=0)
        if mb == 0:
            shifts[i] = -1e9
            continue
        sh = max(0, mb - 50)
        shifts[i] = float(sh)
        for j, v in enumerate(r):
            if v != 0:
                mat[i, j] = float(v >> sh) if sh > 0 else float(v)
    return mat, shifts


def _normalized_gram_log2(mat_sub: np.ndarray, shifts_sub: np.ndarray) -> tuple[float, int]:
    n_r, n_c = mat_sub.shape
    if n_r == 0:
        return 0.0, 0
    if n_r > n_c or np.any(shifts_sub < -1e8):
        return float("inf"), 0
    svals = np.linalg.svd(mat_sub, full_matrices=False, compute_uv=False)
    if len(svals) < n_r:
        return float("inf"), len(svals)
    tol = max(n_r, n_c) * np.finfo(float).eps * float(svals[0])
    rank = int(np.sum(svals > tol))
    if rank < n_r:
        return float("inf"), rank
    log2_vol = float(np.sum(shifts_sub)) + float(np.sum(np.log2(svals)))
    return log2_vol, rank


def exact_log2_gram_volume(rows: list[list[int]]) -> tuple[float, int]:
    """Compute exact 0.5*log2(det(B * B^T)) and rank for arbitrary rectangular giant-int rows."""
    if not rows:
        return 0.0, 0
    n_r = len(rows)
    n_c = len(rows[0])
    if n_r > n_c:
        return float("inf"), 0

    max_span = 0
    for row in rows:
        nz_bits = [abs(v).bit_length() for v in row if v != 0]
        if not nz_bits:
            return float("inf"), 0
        span = max(nz_bits) - min(nz_bits)
        if span > max_span:
            max_span = span

    if max_span <= 38 and n_r <= 24:
        mat, shifts = _rows_to_normalized_matrix(rows)
        vol, rk = _normalized_gram_log2(mat, shifts)
        if rk == n_r and math.isfinite(vol):
            return vol, rk

    import mpmath

    prec = max(2048, 2 * max_span + 32 * n_r + 512)
    with mpmath.workprec(prec):
        ortho: list[list[Any]] = []
        norm_sq: list[Any] = []
        l2_vol = 0.0
        zero = mpmath.mpf(0)
        tol_exp = -(prec - 128)
        for i in range(n_r):
            v = [mpmath.mpf(x) for x in rows[i]]
            init_ns = mpmath.fdot(v, v)
            if init_ns <= zero:
                return float("inf"), i
            for j in range(i):
                ns_j = norm_sq[j]
                if ns_j > zero:
                    mu = mpmath.fdot(v, ortho[j]) / ns_j
                    if mu != zero:
                        oj = ortho[j]
                        v = [vc - mu * oc for vc, oc in zip(v, oj)]
            ns = mpmath.fdot(v, v)
            if ns <= zero or float(mpmath.log(ns / init_ns, 2)) < tol_exp:
                return float("inf"), i
            ortho.append(v)
            norm_sq.append(ns)
            l2_vol += 0.5 * float(mpmath.log(ns, 2))
    return l2_vol, n_r


def _build_shift_pool_matrix(
    n: int,
    e: int,
    delta_bound: float,
    eta_bound: float,
    m: int,
    use_unravel: bool = True,
) -> dict[str, Any]:
    exp_x = math.log2(e) * (delta_bound + 0.002)
    ix = int(exp_x)
    X = max(2, (int(round((2.0 ** (exp_x - ix)) * (1 << 40))) << ix) >> 40)

    exp_y = math.log2(n) * eta_bound + 2.0
    iy = int(exp_y)
    Y = max(2, (int(round((2.0 ** (exp_y - iy)) * (1 << 40))) << iy) >> 40)

    U = X * Y + 1
    A = n + 1
    e_pows = [pow(e, k) for k in range(m + 1)]
    labels: list[tuple[str, int, int, int]] = []
    polys: list[dict[Any, int]] = []

    if use_unravel:
        f_bar = {(1, 0, 0): 1, (0, 1, 0): A}
        f_pows = [{(0, 0, 0): 1}]
        for _ in range(m):
            f_pows.append(mul_u_poly(f_pows[-1], f_bar))
        for k in range(m + 1):
            ek = e_pows[m - k]
            for i in range(m - k + 1):
                labels.append(("x", i, 0, k))
                polys.append({(a, b + i, c): v * ek for (a, b, c), v in f_pows[k].items()})
        for j in range(1, m + 1):
            for k in range(0, m + 1):
                ek = e_pows[m - k]
                labels.append(("y", 0, j, k))
                polys.append(mul_u_poly({(0, 0, j): ek}, f_pows[k]))
        monoms = sorted({mon for po in polys for mon in po}, key=lambda t: (t[2], t[0] + t[1], t[0], t[1]))
        u_p, x_p, y_p = [1], [1], [1]
        for _ in range(max((a for a, _, _ in monoms), default=0)):
            u_p.append(u_p[-1] * U)
        for _ in range(max((b for _, b, _ in monoms), default=0)):
            x_p.append(x_p[-1] * X)
        for _ in range(max((c for _, _, c in monoms), default=0)):
            y_p.append(y_p[-1] * Y)
        scales = [u_p[a] * x_p[b] * y_p[c] for (a, b, c) in monoms]
    else:
        f_xy = {(0, 0): 1, (1, 0): A, (1, 1): 1}
        f_pows_xy = [{(0, 0): 1}]
        for _ in range(m):
            f_pows_xy.append(_mul_xy_poly(f_pows_xy[-1], f_xy))
        for k in range(m + 1):
            ek = e_pows[m - k]
            for i in range(m - k + 1):
                labels.append(("x", i, 0, k))
                polys.append({(bx + i, cy): v * ek for (bx, cy), v in f_pows_xy[k].items()})
        for j in range(1, m + 1):
            for k in range(0, m + 1):
                ek = e_pows[m - k]
                labels.append(("y", 0, j, k))
                polys.append({(bx, cy + j): v * ek for (bx, cy), v in f_pows_xy[k].items()})
        monoms = sorted({mon for po in polys for mon in po}, key=lambda t: (t[0] + t[1], t[1], t[0]))
        x_p, y_p = [1], [1]
        for _ in range(max((b for b, _ in monoms), default=0)):
            x_p.append(x_p[-1] * X)
        for _ in range(max((c for _, c in monoms), default=0)):
            y_p.append(y_p[-1] * Y)
        scales = [x_p[b] * y_p[c] for (b, c) in monoms]

    mon_idx = {mon: idx for idx, mon in enumerate(monoms)}
    n_cols = len(monoms)
    rows: list[list[int]] = []
    for po in polys:
        row = [0] * n_cols
        for mon, val in po.items():
            idx = mon_idx[mon]
            row[idx] = val * scales[idx]
        rows.append(row)

    return {
        "rows": rows,
        "labels": labels,
        "monoms": monoms,
        "scales": scales,
        "X": X,
        "Y": Y,
        "U": U,
        "n_cols": n_cols,
    }


def search_nontriangular_sublattice(
    n: int,
    e: int,
    delta_bound: float,
    eta_bound: float = 0.5,
    m: int = 5,
    use_unravel: bool = True,
    n_steps: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Optimize arbitrary (possibly non-triangular / rectangular) row subset by exact Gram volume."""
    import mpmath

    pool = _build_shift_pool_matrix(n, e, delta_bound, eta_bound, m, use_unravel=use_unravel)
    all_rows = pool["rows"]
    labels = pool["labels"]
    n_bits = n.bit_length()
    em_log2 = m * math.log2(e)
    n_cols = pool["n_cols"]

    x_indices = [idx for idx, lbl in enumerate(labels) if lbl[0] == "x"]
    y_indices = [idx for idx, lbl in enumerate(labels) if lbl[0] == "y"]
    n_x = len(x_indices)
    n_y = len(y_indices)

    max_span = max(
        (
            max((abs(v).bit_length() for v in r if v), default=0)
            - min((abs(v).bit_length() for v in r if v), default=0)
        )
        for r in all_rows
    )
    prec = max(2048, 2 * max_span + 32 * len(all_rows) + 512)
    tol_exp = -(prec - 128)

    with mpmath.workprec(prec):
        zero = mpmath.mpf(0)
        ortho_x: list[list[Any]] = []
        ns_x: list[Any] = []
        l2_vol_x = 0.0
        for xi in x_indices:
            v = [mpmath.mpf(val) for val in all_rows[xi]]
            for j in range(len(ortho_x)):
                mu = mpmath.fdot(v, ortho_x[j]) / ns_x[j]
                if mu != zero:
                    oj = ortho_x[j]
                    v = [vc - mu * oc for vc, oc in zip(v, oj)]
            ns = mpmath.fdot(v, v)
            ortho_x.append(v)
            ns_x.append(ns)
            l2_vol_x += 0.5 * float(mpmath.log(ns, 2))

        # Project all y-shifts orthogonal to span(x_shifts) and build exact y-perp Gram matrix
        y_perp: list[list[Any]] = []
        for yi in y_indices:
            v = [mpmath.mpf(val) for val in all_rows[yi]]
            for j in range(n_x):
                mu = mpmath.fdot(v, ortho_x[j]) / ns_x[j]
                if mu != zero:
                    oj = ortho_x[j]
                    v = [vc - mu * oc for vc, oc in zip(v, oj)]
            y_perp.append(v)

        G_y: list[list[Any]] = [[zero] * n_y for _ in range(n_y)]
        for i in range(n_y):
            for j in range(i, n_y):
                val = mpmath.fdot(y_perp[i], y_perp[j])
                G_y[i][j] = val
                G_y[j][i] = val

        def _score_y_sub(y_sub: list[int]) -> tuple[float, float, int]:
            k_y = len(y_sub)
            r_cnt = n_x + k_y
            l2_y = 0.0
            if k_y > 0:
                D = [zero] * k_y
                L = [[zero] * k_y for _ in range(k_y)]
                for a in range(k_y):
                    ia = y_sub[a]
                    s_diag = G_y[ia][ia]
                    for c in range(a):
                        s_diag -= (L[a][c] ** 2) * D[c]
                    if s_diag <= zero or float(mpmath.log(s_diag / max(G_y[ia][ia], mpmath.mpf(1)), 2)) < tol_exp:
                        return -1e9, float("inf"), n_x + a
                    D[a] = s_diag
                    L[a][a] = mpmath.mpf(1)
                    l2_y += 0.5 * float(mpmath.log(s_diag, 2))
                    for b in range(a + 1, k_y):
                        ib = y_sub[b]
                        s_off = G_y[ib][ia]
                        for c in range(a):
                            s_off -= L[b][c] * L[a][c] * D[c]
                        L[b][a] = s_off / s_diag
            l2_vol = l2_vol_x + l2_y
            asym_norm = (em_log2 - (l2_vol / r_cnt)) / max(1, n_bits)
            hermite_pen = (0.032 * r_cnt + 0.5 * math.log2(max(r_cnt, 2))) / max(1, n_bits)
            return asym_norm - hermite_pen, l2_vol, r_cnt

        cur_y: list[int] = []
        cur_score, cur_vol, _ = _score_y_sub(cur_y)
        remaining = list(range(n_y))
        while remaining:
            best_next = None
            best_sc = cur_score
            for yi in remaining:
                sc, _, _ = _score_y_sub(cur_y + [yi])
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    best_next = yi
            if best_next is None:
                break
            cur_y.append(best_next)
            remaining.remove(best_next)
            cur_score = best_sc

        rng = random.Random(seed)
        best_y = list(cur_y)
        best_score = cur_score
        cur_set = set(cur_y)
        all_y_pos = list(range(n_y))

        for step in range(n_steps):
            cand_set = set(cur_set)
            if rng.random() < 0.75:
                pick = rng.choice(all_y_pos)
                if pick in cand_set:
                    cand_set.remove(pick)
                else:
                    cand_set.add(pick)
            else:
                in_y = list(cand_set)
                out_y = [idx for idx in all_y_pos if idx not in cand_set]
                if in_y and out_y:
                    cand_set.remove(rng.choice(in_y))
                    cand_set.add(rng.choice(out_y))
            cand_list = sorted(cand_set)
            sc, _, _ = _score_y_sub(cand_list)
            temp = 0.008 * max(0.02, 1.0 - step / max(1, n_steps))
            if sc > cur_score or (sc > -1e6 and rng.random() < math.exp((sc - cur_score) / temp)):
                cur_set = cand_set
                cur_score = sc
                if sc > best_score + 1e-7:
                    best_score = sc
                    best_y = cand_list

        best_score, best_vol, _ = _score_y_sub(best_y)

    best_pool_indices = x_indices + [y_indices[p] for p in best_y]
    active_col_set = {
        c for r_idx in best_pool_indices for c, val in enumerate(all_rows[r_idx]) if val != 0
    }
    n_active_cols = len(active_col_set)
    best_labels = [labels[i] for i in best_pool_indices]

    return {
        "m": m,
        "use_unravel": use_unravel,
        "n_rows": len(best_pool_indices),
        "n_cols": n_active_cols,
        "is_square": len(best_pool_indices) == n_active_cols,
        "gram_finite_slack": best_score,
        "gram_log2_vol": best_vol,
        "em_log2": em_log2,
        "kept_y_shifts": [(j, k) for (kind, _, j, k) in best_labels if kind == "y"],
    }


def compare_unravellings(
    n: int,
    e: int,
    delta_bound: float,
    m: int = 5,
    eta_bound: float = 0.5,
) -> dict[str, Any]:
    """Compare unravelling vs no-unravelling and triangular vs non-triangular Gram volume."""
    hc = hill_climb_general_bd(m, delta_bound, eta_bound, n.bit_length())
    km_tri = hc["best_k_mins"]
    b_tri = build_unravelled_basis(n, e, delta_bound, m, km_tri)
    tri_vol, tri_rk = exact_log2_gram_volume(b_tri["rows"])
    em_log2 = m * math.log2(e)
    dim_t = b_tri["dim"]
    n_bits = n.bit_length()
    tri_gram_slack = (em_log2 - tri_vol / dim_t) / n_bits - (
        0.032 * dim_t + 0.5 * math.log2(max(dim_t, 2))
    ) / n_bits

    nt_unravel = search_nontriangular_sublattice(
        n, e, delta_bound, eta_bound=eta_bound, m=m, use_unravel=True, n_steps=200
    )
    nt_raw_xy = search_nontriangular_sublattice(
        n, e, delta_bound, eta_bound=eta_bound, m=m, use_unravel=False, n_steps=200
    )
    return {
        "m": m,
        "delta": delta_bound,
        "triangular_unravelled": {
            "dim": dim_t,
            "k_mins": km_tri,
            "gram_finite_slack": tri_gram_slack,
            "formula_finite_slack": hc["best_eval"]["finite_slack"],
        },
        "nontriangular_unravelled": nt_unravel,
        "nontriangular_raw_xy": nt_raw_xy,
    }


# ---------------------------------------------------------------------------
# 4A. Joint Partial-Prime + Small-d Boneh-Durfee Solver (Double-Impossible Zone)
# ---------------------------------------------------------------------------


def joint_partial_bd_factor(
    n: int,
    e: int,
    p_high: int,
    unknown_p_bits: int,
    delta_bound: float,
    m: int = 4,
    use_bkz_beta: int = 0,
) -> dict[str, Any]:
    """Break RSA when BOTH leaked p MSBs (<50%) and small-d (>0.250) fail standalone attacks."""
    t0 = time.perf_counter()
    p_tilde = p_high + (1 << max(0, unknown_p_bits - 1))
    q_tilde = n // p_tilde
    s_tilde = -(p_tilde + q_tilde)
    A_prime = n + 1 + s_tilde
    Y_joint = 6 * (1 << unknown_p_bits) + 64
    eta = max(0.02, unknown_p_bits / max(1, n.bit_length()))

    hc = hill_climb_general_bd(m, delta_bound, eta=eta, n_bits=n.bit_length())
    km = hc["best_k_mins"]

    res = boneh_durfee_factor(
        n,
        e,
        delta_bound,
        m=m,
        k_mins=km,
        use_native_resultant=True,
        use_bkz_beta=use_bkz_beta,
        A_override=A_prime,
        Y_override=Y_joint,
    )
    res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
    res["eta"] = eta
    res["asymptotic_limit"] = hc["asymptotic_limit"]
    return res


# ---------------------------------------------------------------------------
# 4B. CRT-RSA Small-d_p Generator, Shift Discoverer, and Live Solver
# ---------------------------------------------------------------------------


def generate_crt_rsa(
    bits: int,
    alpha: float,
    delta_dp: float,
    rng: random.Random,
) -> dict[str, int | float]:
    """Generate balanced CRT-RSA key N=p*q with e ~ N^alpha and small d_p ~ N^delta_dp."""
    if alpha <= 0.50:
        raise ValueError("alpha must exceed 0.50 so e > p")
    n, p, q = generate_balanced_semiprime(bits, rng)
    dp_bits = max(12, round(bits * delta_dp))
    r_bits = max(4, round(bits * (alpha - 0.5)))

    while True:
        dp = rng.getrandbits(dp_bits) | (1 << (dp_bits - 1)) | 1
        if math.gcd(dp, p - 1) != 1:
            continue
        k_base = (-pow(p - 1, -1, dp)) % dp
        r_mult = rng.getrandbits(r_bits) | (1 << (r_bits - 1))
        k0 = k_base + r_mult * dp
        e = (1 + k0 * (p - 1)) // dp
        if math.gcd(e, (p - 1) * (q - 1)) == 1:
            dq = pow(e, -1, q - 1)
            return {
                "bits": bits,
                "alpha": e.bit_length() / bits,
                "delta_dp": dp.bit_length() / bits,
                "n": n,
                "e": e,
                "p": p,
                "q": q,
                "dp": dp,
                "dq": dq,
                "k0": k0,
            }


def discover_crt_dp_shifts(
    m: int,
    alpha: float,
    delta_dp: float,
    n_bits: int = 512,
) -> dict[str, Any]:
    """Optimize shift depth parameters (s, t) for f(x, y) = y + e*x - 1 == 0 mod p."""
    eta_x = delta_dp
    eta_y = max(0.0, alpha + delta_dp - 0.5)
    best: dict[str, Any] | None = None
    for t in range(1, m + 1):
        for s in range(0, m + 4):
            exps = [
                max(t - k, 0) + i * eta_x + k * eta_y
                for k in range(m + 1)
                for i in range(m + s - k + 1)
            ]
            dim = len(exps)
            avg = sum(exps) / dim
            asym_slack = 0.5 * t - avg
            pen = (0.030 * dim + 0.5 * math.log2(max(dim, 2))) / max(1, n_bits)
            fin_slack = asym_slack - pen
            if best is None or fin_slack > best["finite_slack"] + 1e-6 or (
                abs(fin_slack - best["finite_slack"]) <= 1e-6 and dim < best["dim"]
            ):
                best = {
                    "m": m,
                    "s": s,
                    "t": t,
                    "dim": dim,
                    "asymptotic_slack": asym_slack,
                    "finite_slack": fin_slack,
                }
    assert best is not None
    return best


def crt_small_dp_factor(
    n: int,
    e: int,
    delta_dp_bound: float,
    m: int = 6,
    s: int | None = None,
    t: int | None = None,
    use_bkz_beta: int = 0,
) -> dict[str, Any]:
    """Factor CRT-RSA modulus N given public exponent e ~ N^alpha when d_p < N^delta_dp_bound."""
    t_start = time.perf_counter()
    bits = n.bit_length()
    alpha_obs = e.bit_length() / bits

    if s is None or t is None:
        cfg = discover_crt_dp_shifts(m, alpha_obs, delta_dp_bound, bits)
        s = cfg["s"]
        t = cfg["t"]

    exp_x = bits * (delta_dp_bound + 0.005)
    ix = int(exp_x)
    X = max(4, (int(round((2.0 ** (exp_x - ix)) * (1 << 40))) << ix) >> 40)

    eta_y = max(0.02, alpha_obs + delta_dp_bound - 0.5 + 0.005)
    exp_y = bits * eta_y
    iy = int(exp_y)
    Y = max(4, (int(round((2.0 ** (exp_y - iy)) * (1 << 40))) << iy) >> 40)

    f_poly = {(0, 1): 1, (1, 0): e, (0, 0): -1}
    f_pows: list[dict[tuple[int, int], int]] = [{(0, 0): 1}]
    for _ in range(m):
        f_pows.append(_mul_xy_poly(f_pows[-1], f_poly))
    n_pows = [pow(n, j) for j in range(t + 1)]

    polys = [
        {(bx + i, cy): v * n_pows[max(t - k, 0)] for (bx, cy), v in f_pows[k].items()}
        for k in range(m + 1)
        for i in range(m + s - k + 1)
    ]
    monoms = sorted({mon for po in polys for mon in po}, key=lambda mc: (mc[1], mc[0]))
    dim = len(monoms)
    if len(polys) != dim:
        raise AssertionError(f"Expected square CRT-RSA matrix, got {len(polys)}x{dim}")

    x_p, y_p = [1], [1]
    for _ in range(max((bx for bx, _ in monoms), default=0)):
        x_p.append(x_p[-1] * X)
    for _ in range(max((cy for _, cy in monoms), default=0)):
        y_p.append(y_p[-1] * Y)
    scales = [x_p[bx] * y_p[cy] for (bx, cy) in monoms]
    mon_idx = {mon: idx for idx, mon in enumerate(monoms)}

    rows: list[list[int]] = []
    for po in polys:
        row = [0] * dim
        for mon, val in po.items():
            idx = mon_idx[mon]
            row[idx] = val * scales[idx]
        rows.append(row)

    t_lll0 = time.perf_counter()
    if use_bkz_beta >= 4:
        reduced = bkz_reduce_fast(rows, beta=use_bkz_beta, max_tours=3, delta=0.99)
    else:
        reduced = lll_reduce_fast(rows, delta=0.99)
    t_lll_ms = (time.perf_counter() - t_lll0) * 1000.0

    t_res0 = time.perf_counter()
    pt_bits_bound = int(math.ceil(0.5 * t * bits)) + 16
    q_dicts = [
        {monoms[c]: reduced[r][c] // scales[c] for c in range(dim) if reduced[r][c] != 0}
        for r in range(min(5, dim))
        if max((abs(v).bit_length() for v in reduced[r]), default=0) <= pt_bits_bound
    ]

    p_found: int | None = None
    dp_found: int | None = None
    method_used: str | None = None

    if len(q_dicts) >= 2:
        x_sym, y_sym = sympy.symbols("x y")
        q_syms = [sympy.Poly.from_dict(qd, x_sym, y_sym, domain=sympy.ZZ) for qd in q_dicts]

        # Path 1: Cooperative linear GCD recovery (instant factor extraction when reduced rows share line)
        for a in range(min(3, len(q_syms))):
            for b in range(a + 1, min(4, len(q_syms))):
                g = sympy.gcd(q_syms[a], q_syms[b])
                if g.total_degree() == 1:
                    gd = g.as_dict()
                    cx = int(gd.get((1, 0), 0))
                    cy = int(gd.get((0, 1), 0))
                    c0 = int(gd.get((0, 0), 0))
                    for num in (abs(e * cy + cx), abs(e * cy - cx)):
                        if num == 0:
                            continue
                        cand_p = math.gcd(num, n)
                        if 1 < cand_p < n:
                            cand_q = n // cand_p
                            if verify_factorization(n, {cand_p: 1, cand_q: 1}):
                                p_found = min(cand_p, cand_q)
                                method_used = "gcd_line"
                                # Also recover dp when |cy| divides small multiplier cleanly
                                dp_cand = abs(cy) if c0 + cy == 0 else None
                                if dp_cand and (e * dp_cand - 1) % (p_found - 1) == 0:
                                    dp_found = dp_cand
                                break
                if p_found is not None:
                    break
            if p_found is not None:
                break

        # Path 2: C99 CRT Resultant + root recovery fallback when rows are coprime
        if p_found is None:
            for a in range(min(3, len(q_dicts))):
                for b in range(a + 1, min(4, len(q_dicts))):
                    if NATIVE_RESULTANT_AVAILABLE:
                        coeffs_x = resultant_y_c(q_dicts[a], q_dicts[b])
                    else:
                        from sympy.polys.euclidtools import dmp_resultant
                        from sympy.polys.rings import ring

                        ryx, _, _ = ring("y,x", sympy.ZZ)
                        da = ryx.from_dict({(cy, bx): sympy.ZZ(v) for (bx, cy), v in q_dicts[a].items()}).to_dense()
                        db = ryx.from_dict({(cy, bx): sympy.ZZ(v) for (bx, cy), v in q_dicts[b].items()}).to_dense()
                        rd = dmp_resultant(da, db, 1, sympy.ZZ)
                        coeffs_x = [int(c) for c in reversed(rd)] if rd else []
                    if len(coeffs_x) <= 1:
                        continue
                    for xc in find_small_integer_roots(coeffs_x, X):
                        if xc <= 0:
                            continue
                        for qd in (q_dicts[a], q_dicts[b]):
                            y_acc: dict[int, int] = {}
                            for (bx, cy), v in qd.items():
                                y_acc[cy] = y_acc.get(cy, 0) + v * pow(xc, bx)
                            my = max((cy for cy, vv in y_acc.items() if vv != 0), default=0)
                            if my <= 0:
                                continue
                            for yc in find_small_integer_roots([y_acc.get(j, 0) for j in range(my + 1)], Y):
                                val = e * xc + yc - 1
                                if val != 0:
                                    cand_p = math.gcd(abs(val), n)
                                    if 1 < cand_p < n and verify_factorization(n, {cand_p: 1, n // cand_p: 1}):
                                        p_found = min(cand_p, n // cand_p)
                                        dp_found = xc
                                        method_used = "crt_resultant"
                                        break
                            if p_found is not None:
                                break
                        if p_found is not None:
                            break
                    if p_found is not None:
                        break
                if p_found is not None:
                    break

    t_res_ms = (time.perf_counter() - t_res0) * 1000.0
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "solved": p_found is not None,
        "factor": p_found,
        "dp_found": dp_found,
        "method_used": method_used,
        "elapsed_ms": elapsed_ms,
        "t_lll_ms": t_lll_ms,
        "t_res_ms": t_res_ms,
        "m": m,
        "s": s,
        "t": t,
        "dim": dim,
    }
