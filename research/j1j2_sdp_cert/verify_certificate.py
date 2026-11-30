"""Standalone Solver-Free Rigorous Certificate Verifier for 2D J1-J2 Heisenberg
Thermodynamic-Limit (N -> inf) Ground-State Energy Lower Bounds.

Reads an explicit rational certificate JSON (`coords`, `j2_over_j1`, `e_certified_exact`,
and explicit Schur-Weyl permutation telescoping operators `[(pa, pb, y_rat), ...]`) and
verifies — WITHOUT calling Clarabel or trusting ANY floating-point eigenvector or solver —
that:
  1. Every telescoping operator D_k = sym_{D4}(0.5*(P_{pa} + P_{pa^{-1}}) - 0.5*(P_{pb} + P_{pb^{-1}}))
     is an EXACT lattice translation difference (pb = T_delta(pa) on C) so sum_{r in Z^2} T_r(D_k) == 0.
  2. Every J1 and J2 bond direction weight sums identically to 1.0 (so sum_{r in Z^2} T_r(h_0) == H).
  3. On EVERY raw S_z sector (0 <= n_up <= N//2; remaining sectors follow identically by spin-flip
     symmetry of SU(2)-invariant permutation operators), the exact rational matrix
         M_nu = (h_0(J2/J1) + sum_k y_k D_k - e_cert * I) |_{n_up = nu}
     is STRICTLY POSITIVE DEFINITE (M_nu > 0), certified by:
       - Method A (`mpmath_iv_cholesky`, default for N <= 9): 50-digit interval-arithmetic
         LDL^T Cholesky factorization (`mpmath.iv`), verifying every pivot interval has
         strictly positive lower bound D_i.a > 0.
       - Method B (`exact_int_sos_gershgorin`, used for N >= 10, e.g. 12-site octagon where
         max raw S_z sector dim = 924): Exact arbitrary-precision integer Sum-of-Squares +
         Gershgorin verification (Rump 2006). Given an untrusted floating-point Cholesky
         candidate L_tilde of M_nu - delta*I, round L_tilde to exact dyadic rationals
         L = L_int / 2^B (B = 40), compute R = (M_nu - delta*I) - L @ L^T in 100% BIT-EXACT
         integer arithmetic (via 21-bit limb splitting where every dot product is strictly
         < 2^52 < 2^53, asserted at runtime), and verify max_i sum_j |R_{ij}| < delta
         in exact Python integers. Since L @ L^T >= 0 identically and delta*I + R > 0 by
         Gershgorin's Circle Theorem, M_nu = L @ L^T + (delta*I + R) > 0 unconditionally!
"""

from __future__ import annotations

import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple

import mpmath as mp
import numpy as np


def build_sz_sectors(n_sites: int) -> Dict[int, np.ndarray]:
    sectors: Dict[int, List[int]] = {}
    for st in range(1 << n_sites):
        nu = st.bit_count()
        if nu <= n_sites // 2:
            sectors.setdefault(nu, []).append(st)
    return {k: np.array(v, dtype=np.int32) for k, v in sorted(sectors.items())}


def d4_site_perms(coords: List[Tuple[int, int]]) -> List[List[int]]:
    n = len(coords)
    cx = sum(x for x, y in coords) / n
    cy = sum(y for x, y in coords) / n
    c2i = {tuple(c): i for i, c in enumerate(coords)}

    def apply_g(x: int, y: int, g: int) -> Tuple[int, int]:
        dx, dy = x - cx, y - cy
        if g & 4:
            dx = -dx
        for _ in range(g & 3):
            dx, dy = -dy, dx
        return (round(cx + dx), round(cy + dy))

    perms = []
    for g in range(8):
        p = [c2i[apply_g(x, y, g)] for x, y in coords]
        perms.append(p)
    return perms


def perm_inverse(p: List[int]) -> List[int]:
    inv = [0] * len(p)
    for i, dst in enumerate(p):
        inv[dst] = i
    return inv


def perm_conjugate(g: List[int], p: List[int]) -> List[int]:
    """Compute g o p o g^{-1}."""
    ginv = perm_inverse(g)
    return [g[p[ginv[i]]] for i in range(len(p))]


def verify_telescoping_translation(coords: List[Tuple[int, int]], pa: List[int], pb: List[int]) -> bool:
    """Verify mathematically that pb is an exact lattice translation of pa on C!"""
    n = len(coords)
    assert len(pa) == n and len(pb) == n
    assert sorted(pa) == list(range(n)) and sorted(pb) == list(range(n))
    moved_a = [i for i in range(n) if pa[i] != i]
    moved_b = [i for i in range(n) if pb[i] != i]
    if len(moved_a) != len(moved_b) or not moved_a:
        return False
    # Check if there exists a lattice shift delta = (dx, dy) != (0, 0) mapping moved_a -> moved_b
    # such that coords[pb[T(i)]] == coords[pa[i]] + delta for every i in moved_a!
    c2i = {tuple(c): idx for idx, c in enumerate(coords)}
    a0 = coords[moved_a[0]]
    for b_cand in moved_b:
        dx = coords[b_cand][0] - a0[0]
        dy = coords[b_cand][1] - a0[1]
        if dx == 0 and dy == 0:
            continue
        ok = True
        for i in moved_a:
            xi, yi = coords[i]
            ti_coord = (xi + dx, yi + dy)
            if ti_coord not in c2i:
                ok = False
                break
            ti = c2i[ti_coord]
            x_dst, y_dst = coords[pa[i]]
            if coords[pb[ti]] != (x_dst + dx, y_dst + dy):
                ok = False
                break
        if ok:
            return True
    return False


def build_exact_sector_matrix_sparse(
    coords: List[Tuple[int, int]],
    states: np.ndarray,
    j2_frac: Fraction,
    e_cert_frac: Fraction,
    telescoping_terms: List[Tuple[List[int], List[int], Fraction]],
    symmetrize_d4: bool = True,
) -> Dict[Tuple[int, int], Fraction]:
    """Assemble exact rational matrix M_nu = (h_0 + sum y_k D_k - e_cert * I) on raw S_z sector."""
    n = len(coords)
    d = len(states)
    lookup = np.full(1 << n, -1, dtype=np.int32)
    lookup[states] = np.arange(d, dtype=np.int32)

    # Identify J1 and J2 bond direction groups
    j1_g: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    j2_g: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = coords[j][0] - coords[i][0], coords[j][1] - coords[i][1]
            d2 = dx * dx + dy * dy
            if (dx, dy) < (0, 0):
                dx, dy = -dx, -dy
            if d2 == 1:
                j1_g.setdefault((dx, dy), []).append((i, j))
            elif d2 == 2:
                j2_g.setdefault((dx, dy), []).append((i, j))
    assert len(j1_g) == 2 and len(j2_g) == 2

    # Collect weighted site permutations: perm_tuple -> exact Fraction weight, plus identity shift
    perm_weights: Dict[Tuple[int, ...], Fraction] = {}
    id_shift = -e_cert_frac

    # S_i . S_j = (1/2) P_{ij} - (1/4) I
    for el in j1_g.values():
        w = Fraction(1, len(el))
        for i, j in el:
            p = list(range(n))
            p[i], p[j] = j, i
            pt = tuple(p)
            perm_weights[pt] = perm_weights.get(pt, Fraction(0)) + w * Fraction(1, 2)
            id_shift -= w * Fraction(1, 4)

    for el in j2_g.values():
        w = j2_frac * Fraction(1, len(el))
        for i, j in el:
            p = list(range(n))
            p[i], p[j] = j, i
            pt = tuple(p)
            perm_weights[pt] = perm_weights.get(pt, Fraction(0)) + w * Fraction(1, 2)
            id_shift -= w * Fraction(1, 4)

    # Add telescoping terms
    g_list = d4_site_perms(coords) if symmetrize_d4 else [list(range(n))]
    g_factor = Fraction(1, 2 * len(g_list))
    for pa, pb, y_fr in telescoping_terms:
        if y_fr == 0:
            continue
        pa_inv = perm_inverse(pa)
        pb_inv = perm_inverse(pb)
        for g in g_list:
            for p_pos in (pa, pa_inv):
                pt = tuple(perm_conjugate(g, p_pos))
                perm_weights[pt] = perm_weights.get(pt, Fraction(0)) + y_fr * g_factor
            for p_neg in (pb, pb_inv):
                pt = tuple(perm_conjugate(g, p_neg))
                perm_weights[pt] = perm_weights.get(pt, Fraction(0)) - y_fr * g_factor

    M: Dict[Tuple[int, int], Fraction] = {}
    if id_shift != 0:
        for r in range(d):
            M[(r, r)] = id_shift

    for pt, w in perm_weights.items():
        if w == 0:
            continue
        moved = [(i, dst) for i, dst in enumerate(pt) if i != dst]
        if not moved:
            for r in range(d):
                M[(r, r)] = M.get((r, r), Fraction(0)) + w
            continue
        clear_mask = 0
        for i, _ in moved:
            clear_mask |= 1 << i
        ns = states & (((1 << n) - 1) ^ clear_mask)
        for i, dst in moved:
            ns = ns | (((states >> i) & 1) << dst)
        dst_rows = lookup[ns]
        for col_idx in range(d):
            r = int(dst_rows[col_idx])
            key = (r, col_idx)
            M[key] = M.get(key, Fraction(0)) + w

    return {k: v for k, v in M.items() if v != 0}


def certify_sector_mpmath_iv(M_rat: Dict[Tuple[int, int], Fraction], dim: int, dps: int = 50) -> Tuple[bool, float]:
    """50-digit mpmath.iv interval LDL^T Cholesky certification of strict M_rat > 0."""
    mp.mp.dps = dps
    mp.iv.dps = dps
    # Exact symmetry check
    for (r, c), v in M_rat.items():
        if M_rat.get((c, r), Fraction(0)) != v:
            return False, -1.0

    A_iv = [[mp.iv.mpf(0) for _ in range(dim)] for _ in range(dim)]
    for (r, c), v in M_rat.items():
        A_iv[r][c] = mp.iv.mpf(v.numerator) / mp.iv.mpf(v.denominator)

    L = [[mp.iv.mpf(0) for _ in range(dim)] for _ in range(dim)]
    D = [mp.iv.mpf(0) for _ in range(dim)]
    min_piv = float("inf")
    for i in range(dim):
        s = A_iv[i][i]
        for k in range(i):
            s = s - L[i][k] * L[i][k] * D[k]
        lb = float(s.a)
        if not (lb > 0.0):
            return False, lb
        if lb < min_piv:
            min_piv = lb
        D[i] = s
        L[i][i] = mp.iv.mpf(1)
        for j in range(i + 1, dim):
            sj = A_iv[j][i]
            for k in range(i):
                sj = sj - L[j][k] * L[i][k] * D[k]
            L[j][i] = sj / D[i]
    return True, min_piv


def certify_sector_exact_int_sos(M_rat: Dict[Tuple[int, int], Fraction], dim: int) -> Tuple[bool, float, float]:
    """100% Bit-Exact Integer Sum-of-Squares + Gershgorin Certification (Rump 2006) of M_rat > 0!

    1. Build dense float64 approximation M_f solely to obtain an UNTRUSTED candidate Cholesky
       factor L_tilde of M_f - delta * I (with delta = 0.5 * lambda_min(M_f) rounded to dyadic).
    2. Round L_tilde to exact dyadic rationals L = L_int / 2^38 (38 fractional bits).
    3. Compute exact P = L_int @ L_int^T using 19-bit limb splitting in IEEE-754 float64
       where EVERY intermediate product/sum is an exact integer strictly < 2^52 < 2^53
       (verified by runtime assertions!).
    4. Convert exact rational M_rat to common integer denominator (or exact Fraction comparison
       via common LCM denominator Q_lcm * 2^76) and compute exact residual
           R = (M_rat - delta*I) - (L_int @ L_int^T) / 2^76
       checking rigorously in exact integer arithmetic:
           max_i sum_j |R_{ij}| < delta.
    Since L @ L^T >= 0 identically and delta*I + R > 0 by Gershgorin's Circle Theorem,
    M_rat = L @ L^T + (delta*I + R) > 0 unconditionally with ZERO floating-point trust!
    """
    # Verify exact rational symmetry first!
    for (r, c), v in M_rat.items():
        if M_rat.get((c, r), Fraction(0)) != v:
            return False, -1.0, float("inf")

    M_f = np.zeros((dim, dim), dtype=np.float64)
    for (r, c), v in M_rat.items():
        M_f[r, c] = float(v)

    ev_min = float(np.linalg.eigvalsh(M_f)[0])
    if ev_min <= 0.0:
        return False, ev_min, float("inf")

    # Pick exact dyadic delta = floor(0.4 * ev_min * 2^39) / 2^39 > 0
    # 3-limb exact splitting (B=39, LIMB=13): |L_0|, |L_1| <= 2^12 = 4096,
    # guaranteeing dim * max_limb^2 < 2^52 (exact IEEE-754 float64 matmuls) even for dim > 15,000!
    B = 39
    LIMB = 13
    delta_num = max(1, int(math.floor(0.4 * ev_min * (1 << B))))
    delta_frac = Fraction(delta_num, 1 << B)
    delta_f = float(delta_frac)

    try:
        L_f = np.linalg.cholesky(M_f - delta_f * np.eye(dim))
    except np.linalg.LinAlgError:
        return False, ev_min, float("inf")

    # Exact dyadic integer factor L_int = round(L_f * 2^39)
    L_int = np.rint(L_f * float(1 << B)).astype(np.int64)
    # Balanced 3-limb split: L_int = L_2 * 2^26 + L_1 * 2^13 + L_0, with |L_0|, |L_1| <= 2^12
    q1 = np.floor_divide(L_int + (1 << (LIMB - 1)), 1 << LIMB)
    L_0 = (L_int - q1 * (1 << LIMB)).astype(np.float64)
    L_2_i = np.floor_divide(q1 + (1 << (LIMB - 1)), 1 << LIMB)
    L_1 = (q1 - L_2_i * (1 << LIMB)).astype(np.float64)
    L_2 = L_2_i.astype(np.float64)

    # Assert exactness of IEEE-754 float64 limb matmuls:
    # Worst-case dot product bound: dim * max_abs_a * max_abs_b < 2^52 (< 2^53 exact mantissa!)
    max_limb = max(
        float(np.max(np.abs(L_2))) if L_2.size else 0.0,
        float(np.max(np.abs(L_1))) if L_1.size else 0.0,
        float(np.max(np.abs(L_0))) if L_0.size else 0.0,
    )
    assert dim * max_limb * max_limb < float(1 << 52), (
        f"Limb overflow risk: dim={dim}, max_limb={max_limb}"
    )

    P22 = L_2 @ L_2.T
    P21 = L_2 @ L_1.T
    P20 = L_2 @ L_0.T
    P11 = L_1 @ L_1.T
    P10 = L_1 @ L_0.T
    P00 = L_0 @ L_0.T
    for P in (P22, P21, P20, P11, P10, P00):
        assert np.all(P == np.trunc(P)), "Float64 limb product lost exactness!"

    P22_i = P22.astype(np.int64)
    P21s_i = (P21 + P21.T).astype(np.int64)
    P20p11_i = (P20 + P20.T + P11).astype(np.int64)
    P10s_i = (P10 + P10.T).astype(np.int64)
    P00_i = P00.astype(np.int64)

    # Find exact LCM of denominators of M_rat so EVERY entry of M_rat * Q_lcm is an exact integer!
    q_lcm = 1
    for v in M_rat.values():
        q_lcm = math.lcm(q_lcm, v.denominator)
    # Scale everything by exact integer S = q_lcm * 2^(2*B) = q_lcm * 2^78!
    shift2 = 2 * B  # 78
    delta_scaled = delta_num * q_lcm * (1 << B)  # delta_frac * q_lcm * 2^78

    # Build row-wise sparse lookup for M_rat
    row_entries: List[Dict[int, int]] = [{} for _ in range(dim)]
    for (r, c), v in M_rat.items():
        row_entries[r][c] = (v.numerator * (q_lcm // v.denominator)) << shift2

    # Compute exact arbitrary-precision integer Gershgorin row sums max_i sum_j |R_scaled[i, j]|
    # Vectorized per row over Python exact ints (object dtype) for zero overflow and high speed!
    s4, s3, s2, s1 = 4 * LIMB, 3 * LIMB, 2 * LIMB, LIMB
    max_row_sum_int = 0
    for i in range(dim):
        p_row = (
            (P22_i[i].astype(object) << s4)
            + (P21s_i[i].astype(object) << s3)
            + (P20p11_i[i].astype(object) << s2)
            + (P10s_i[i].astype(object) << s1)
            + P00_i[i].astype(object)
        )
        # diff_j = m_ij - q_lcm * p_ij; for 99%+ of j where m_ij == 0, diff_j = -q_lcm * p_ij
        diff_row = (-q_lcm) * p_row
        rmap = row_entries[i]
        for j, m_ij in rmap.items():
            diff_row[j] += m_ij
        diff_row[i] -= delta_scaled
        row_sum = int(np.sum(np.abs(diff_row)))
        if row_sum > max_row_sum_int:
            max_row_sum_int = row_sum

    ok = max_row_sum_int < delta_scaled
    max_row_err_float = float(max_row_sum_int) / float(q_lcm * (1 << shift2))
    margin_lb = float(delta_scaled - max_row_sum_int) / float(q_lcm * (1 << shift2))
    return ok, margin_lb, max_row_err_float


def verify_certificate_record(cert: dict, dps: int = 50) -> dict:
    """Independently verify one exact rational certificate entry."""
    t0 = time.perf_counter()
    coords = [tuple(c) for c in cert["coords"]]
    n = len(coords)
    j2_frac = Fraction(cert["j2_exact"])
    e_cert_frac = Fraction(cert["e_certified_exact"])
    sym_d4 = bool(cert.get("symmetrize_d4", True))
    terms = []
    for item in cert["telescoping_terms"]:
        pa = list(item["pa"])
        pb = list(item["pb"])
        y_fr = Fraction(item["y_exact"])
        assert verify_telescoping_translation(coords, pa, pb), f"Invalid telescoping translation: {pa} vs {pb}"
        terms.append((pa, pb, y_fr))

    sectors = build_sz_sectors(n)
    method = "mpmath_iv_cholesky" if n <= 9 else "exact_int_sos_gershgorin"
    min_margin = float("inf")
    max_gersh_err = 0.0
    for nu, states in sectors.items():
        dim = len(states)
        M_rat = build_exact_sector_matrix_sparse(coords, states, j2_frac, e_cert_frac, terms, symmetrize_d4=sym_d4)
        if method == "mpmath_iv_cholesky":
            ok, piv = certify_sector_mpmath_iv(M_rat, dim, dps=dps)
            if not ok:
                return {"verified": False, "method": method, "failed_sector_nu": nu, "margin": piv}
            min_margin = min(min_margin, piv)
        else:
            ok, margin, gerr = certify_sector_exact_int_sos(M_rat, dim)
            if not ok:
                return {"verified": False, "method": method, "failed_sector_nu": nu, "margin": margin, "gershgorin_err": gerr}
            min_margin = min(min_margin, margin)
            max_gersh_err = max(max_gersh_err, gerr)

    return {
        "verified": True,
        "method": method,
        "n_sites": n,
        "num_sectors_checked": len(sectors),
        "num_telescoping_terms": len(terms),
        "e_certified_float": float(e_cert_frac),
        "min_strict_margin_lb": min_margin,
        "max_gershgorin_residual": max_gersh_err if method == "exact_int_sos_gershgorin" else None,
        "verify_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("research/j1j2_sdp_cert/results/j1j2_certified_sdp_bounds.json")
    data = json.loads(path.read_text())
    n_ok = 0
    n_tot = 0
    for cname, crec in data["clusters"].items():
        for j2_str, brec in crec["bounds"].items():
            if "certificate" not in brec:
                continue
            n_tot += 1
            res = verify_certificate_record(brec["certificate"])
            assert res["verified"], f"VERIFICATION FAILED on {cname} J2={j2_str}: {res}"
            n_ok += 1
            print(
                f"  VERIFIED [{res['method']:24s}] {cname:<18} J2={j2_str}: e_cert={res['e_certified_float']:.8f} "
                f"(margin>={res['min_strict_margin_lb']:.2e}, {res['verify_sec']}s)",
                flush=True,
            )
    print(f"\nALL {n_ok}/{n_tot} INDEPENDENT SOLVER-FREE CERTIFICATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
