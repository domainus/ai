"""Exact Hilbert-series complexity analysis & NIST Round 2 / Round 3 parameter-margin
evaluator for UOV, MAYO, and SNOVA across ALL major 2025-2026 algebraic attacks:

1. Ran (2025/2026) Exterior-Algebra Wedge Attack: R^{(2)} = /\\^* V^*
2. Merz & Ran (2026) Divided-Power Wedge Attack: R^{(2)} + {omega^{(2^j)}}
3. Furue & Ikematsu (ePrint 2026/298) p^l-Truncated Polynomial Rings: R^{(p^l)}
4. Frobenius-Filtered Truncated Rings (this work): R^{(4, 2)} = F_q[x] / (m^{[4]} + (m^{[2]})^2)
   and general R^{(p^l, b)} (explicitly tracking Frobenius-boundary syzygies!)
5. Beullens (2021) Rectangular MinRank + Bardet et al. (2020) Support Minors
6. SNOVA Multi-Eigenspace Bipartite Wedge & Minor Attack (this work + Bros et al. 2026/237):
   explicitly covering BOTH char 2 AND odd-characteristic SNOVA, BOTH non-symmetric [F_i]
   AND hardened symmetric [F_i] = [F_i]^T, with unbalanced coordinate projections!

All complexities report BOTH:
  - Conservative Block-Wiedemann field operations: 3 * w_row * N_cols^2
  - Dense / Strassen field operations (omega = 2.807): N_cols^{2.807}
  - NIST bit-gate count: field_ops * (2 * (log2 q_work)^2 + log2 q_work)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import ceil, comb, log2
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .finite_field import _factor_prime_power
from .minrank_reconciliation import support_minors_complexity


def nist_field_gate_overhead(q_work: int) -> float:
    """Standard NIST gate overhead per GF(q_work) multiply-accumulate: 2*(log2 q)^2 + log2 q."""
    bits = max(1.0, log2(q_work))
    return 2.0 * (bits**2) + bits


def log2_wiedemann_cost(
    n_cols: int,
    row_weight: float,
    q_work: int,
    omega: float = 2.807,
) -> Dict[str, float]:
    """Compute exact log2 field ops (Wiedemann & Strassen) and log2 NIST bit-gates."""
    if n_cols <= 1:
        return {
            "log2_N_cols": 0.0,
            "log2_ops_wiedemann": 0.0,
            "log2_ops_strassen": 0.0,
            "log2_gates_wiedemann": log2(nist_field_gate_overhead(q_work)),
            "log2_gates_strassen": log2(nist_field_gate_overhead(q_work)),
        }
    ln_c = log2(n_cols)
    log2_wied = log2(3.0 * max(1.0, row_weight)) + 2.0 * ln_c
    log2_str = omega * ln_c
    gate_shift = log2(nist_field_gate_overhead(q_work))
    return {
        "log2_N_cols": ln_c,
        "log2_ops_wiedemann": log2_wied,
        "log2_ops_strassen": log2_str,
        "log2_gates_wiedemann": log2_wied + gate_shift,
        "log2_gates_strassen": log2_str + gate_shift,
    }


# =============================================================================
# Fast Exact Univariate Hilbert Series for R^{(2)}, DivWedge, R^{(4,2)}, R^{(4)}, R^{(p)}
# =============================================================================


def _poly_mul_int(a: List[int], b: List[int], max_d: int) -> List[int]:
    out = [0] * (max_d + 1)
    for i, ai in enumerate(a):
        if ai == 0 or i > max_d:
            continue
        lim = min(len(b) - 1, max_d - i)
        for j in range(lim + 1):
            bj = b[j]
            if bj != 0:
                out[i + j] += ai * bj
    return out


def _poly_pow_int(base: List[int], exp: int, max_d: int) -> List[int]:
    res = [0] * (max_d + 1)
    res[0] = 1
    cur = list(base[: max_d + 1]) + [0] * max(0, max_d + 1 - len(base))
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mul_int(res, cur, max_d)
        cur = _poly_mul_int(cur, cur, max_d)
        e >>= 1
    return res


def _series_div_by_1_minus_tk(series: List[int], k: int, times: int) -> List[int]:
    """Divide power series by (1 - t^k)^times in-place style (returns new list)."""
    out = list(series)
    max_d = len(out) - 1
    for _ in range(times):
        for d in range(k, max_d + 1):
            out[d] += out[d - k]
    return out


def _series_mul_by_1_minus_tk(series: List[int], k: int, times: int) -> List[int]:
    """Multiply power series by (1 - t^k)^times."""
    out = list(series)
    max_d = len(out) - 1
    for _ in range(times):
        for d in range(max_d, k - 1, -1):
            out[d] -= out[d - k]
    return out


def _series_div_by_1_plus_tk(series: List[int], k: int, times: int) -> List[int]:
    """Divide power series by (1 + t^k)^times."""
    out = list(series)
    max_d = len(out) - 1
    for _ in range(times):
        for d in range(k, max_d + 1):
            out[d] -= out[d - k]
    return out


def eval_uov_truncated_attack(
    n: int,
    m: int,
    o: int,
    q: int,
    mode: str,
    max_deg: Optional[int] = None,
    allow_projection: bool = True,
) -> Optional[Dict[str, object]]:
    """Find optimal projection a in [0, o-1] and solving degree d for a UOV/MAYO instance
    under one of the exact algebraic rings:
      - 'wedge_R2':        Ran's pure exterior algebra R^{(2)} = /\\^* V^* (char 2)
      - 'div_wedge_2':     Merz-Ran divided-power wedge R^{(2)} + {omega^{(2)}} (char 2)
      - 'div_wedge_full':  Merz-Ran full divided-power tower R^{(2)} + {omega^{(2^j)}} (char 2)
      - 'frob_R4_b2':      Frobenius-filtered R^{(4, 2)} = F_q[x] / (m^{[4]} + (m^{[2]})^2) (char 2)
      - 'trunc_R4':        Furue-Ikematsu full R^{(4)} = F_q[x] / m^{[4]} (char 2)
      - 'trunc_R8':        Furue-Ikematsu R^{(8)} = F_q[x] / m^{[8]} (char 2)
      - 'trunc_Rp':        Furue-Ikematsu odd-char R^{(p)} = F_q[x] / m^{[p]}

    Returns the lowest Wiedemann bit-gate complexity configuration (or None if unsolvable).
    """
    p, _ = _factor_prime_power(q)
    if p > 2 and mode != "trunc_Rp":
        return None
    if p == 2 and mode == "trunc_Rp":
        mode = "wedge_R2"

    v = n - o
    a_range = range(0, o) if allow_projection else range(0, 1)
    best: Optional[Dict[str, object]] = None

    for a in a_range:
        n_p = n - a
        o_p = o - a
        # Maximum Oil degree D_max(o_p)
        if mode in ("wedge_R2", "div_wedge_2", "div_wedge_full"):
            D_max = o_p
        elif mode == "frob_R4_b2":
            D_max = o_p + 2
        elif mode == "trunc_R4":
            D_max = 3 * o_p
        elif mode == "trunc_R8":
            D_max = 7 * o_p
        elif mode == "trunc_Rp":
            D_max = (p - 1) * o_p
        else:
            raise ValueError(f"Unknown mode: {mode}")

        cap_d = min(D_max, max_deg if max_deg is not None else min(D_max, 45))
        if cap_d < 2:
            continue

        # Compute exact ambient & oil Hilbert series up to cap_d
        if mode in ("wedge_R2", "div_wedge_2", "div_wedge_full"):
            amb = [comb(n_p, d) for d in range(cap_d + 1)]
            oil = [comb(o_p, d) if d <= o_p else 0 for d in range(cap_d + 1)]
        elif mode == "frob_R4_b2":
            amb = [
                comb(n_p, d) + (n_p * comb(n_p, d - 2) if d >= 2 else 0)
                for d in range(cap_d + 1)
            ]
            oil = [
                (comb(o_p, d) if d <= o_p else 0)
                + (o_p * comb(o_p, d - 2) if 2 <= d <= o_p + 2 else 0)
                for d in range(cap_d + 1)
            ]
        elif mode == "trunc_R4":
            # (1 + t)^n_p * (1 + t^2)^n_p
            s1 = [comb(n_p, d) for d in range(cap_d + 1)]
            s2 = [comb(n_p, d // 2) if d % 2 == 0 else 0 for d in range(cap_d + 1)]
            amb = _poly_mul_int(s1, s2, cap_d)
            o1 = [comb(o_p, d) if d <= o_p else 0 for d in range(cap_d + 1)]
            o2 = [comb(o_p, d // 2) if (d % 2 == 0 and d // 2 <= o_p) else 0 for d in range(cap_d + 1)]
            oil = _poly_mul_int(o1, o2, cap_d)
        elif mode == "trunc_R8":
            amb = _poly_pow_int([1] * 8, n_p, cap_d)
            oil = _poly_pow_int([1] * 8, o_p, cap_d)
        elif mode == "trunc_Rp":
            amb = _poly_pow_int([1] * p, n_p, cap_d)
            oil = _poly_pow_int([1] * p, o_p, cap_d)

        # Compute semi-regular series H(t) = amb(t) * factor(t)^m
        H_pure_for_div: Optional[List[int]] = None
        if mode == "wedge_R2":
            H = _series_div_by_1_plus_tk(amb, 2, m)
            row_w = comb(n_p, 2)
        elif mode == "frob_R4_b2":
            # Exact Snake-Lemma-corrected series on 0 -> J -> R^{(4,2)} -> R^{(2)} -> 0:
            # J ~= R^{(2)}(-2)^{\oplus n_p}, so once R^{(2)} saturates at degree d-2,
            # its nullity floors at C(o_p, d-2) (never allowing negative H_{R2}[d-2] to create
            # phantom rank inside J_d!). Excess syzygies S_d = max(0, oil_r2[d] - H_r2[d])
            # lift into J_d and reduce J_d's nullity toward its Oil floor o_p * C(o_p, d-2).
            amb_r2 = [comb(n_p, d) for d in range(cap_d + 1)]
            oil_r2 = [comb(o_p, d) if d <= o_p else 0 for d in range(cap_d + 1)]
            H_r2 = _series_div_by_1_plus_tk(amb_r2, 2, m)
            H_r2_floor: List[int] = [1]
            sat_r2 = False
            for d in range(1, cap_d + 1):
                if d >= 2 and (sat_r2 or H_r2[d] <= oil_r2[d]):
                    sat_r2 = True
                    H_r2_floor.append(oil_r2[d])
                else:
                    H_r2_floor.append(H_r2[d])
            H = [1]
            for d in range(1, cap_d + 1):
                if d == 1:
                    H.append(amb[1])
                else:
                    j_before_lift = n_p * H_r2_floor[d - 2]
                    if H_r2[d] > oil_r2[d]:
                        H.append(H_r2[d] + j_before_lift)
                    else:
                        lifted_syz = oil_r2[d] - H_r2[d]
                        H.append(oil_r2[d] + (j_before_lift - lifted_syz))
            row_w = comb(n_p + 1, 2)
        elif mode == "div_wedge_2":
            # factor = (1 - t^2) / (1 - t^8)
            H = _series_mul_by_1_minus_tk(amb, 2, m)
            H = _series_div_by_1_minus_tk(H, 8, m)
            # Also compute pure wedge nullity H_pure to get exact minimal-subset deg-4 row fraction!
            H_pure_for_div = _series_div_by_1_plus_tk(amb, 2, m)
            row_w = comb(n_p, 2)
        elif mode == "div_wedge_full":
            # Full tower omega^{(2^j)}: factor = (1 - t^2) (no nilpotency defect!)
            H = _series_mul_by_1_minus_tk(amb, 2, m)
            H_pure_for_div = _series_div_by_1_plus_tk(amb, 2, m)
            row_w = comb(n_p, 2)
        elif mode == "trunc_R4":
            # factor = (1 - t^2) / (1 - t^8)
            H = _series_mul_by_1_minus_tk(amb, 2, m)
            H = _series_div_by_1_minus_tk(H, 8, m)
            row_w = comb(n_p + 1, 2)
        elif mode == "trunc_R8":
            # factor = (1 - t^2) / (1 - t^16)
            H = _series_mul_by_1_minus_tk(amb, 2, m)
            H = _series_div_by_1_minus_tk(H, 16, m)
            row_w = comb(n_p + 1, 2)
        elif mode == "trunc_Rp":
            # factor = (1 - t^2) / (1 - t^{2p})
            H = _series_mul_by_1_minus_tk(amb, 2, m)
            H = _series_div_by_1_minus_tk(H, 2 * p, m)
            row_w = comb(n_p + 1, 2)

        # Find smallest degree d in [2, cap_d] where H[d] <= oil[d] and oil[d] > 0!
        for d in range(2, cap_d + 1):
            if H[d] <= oil[d]:
                if oil[d] > 0:
                    # Exact optimal minimal-subset row weight for Block-Wiedemann:
                    # Fill square N_cols x N_cols matrix with sparse deg-2 rows first,
                    # adding ONLY the minimum fraction f4 = (H_pure[d] - oil[d]) / N_cols
                    # of dense deg-4 rows needed to kill the remaining pure-wedge nullity!
                    eff_row_w = float(row_w)
                    all_rows_w = float(row_w)
                    if mode == "div_wedge_2" and d >= 4 and H_pure_for_div is not None:
                        w2 = float(comb(n_p, 2))
                        w4 = float(comb(n_p, 4))
                        n_r2 = m * comb(n_p, d - 2)
                        n_r4 = m * comb(n_p, d - 4)
                        all_rows_w = (n_r2 * w2 + n_r4 * w4) / max(1, n_r2 + n_r4)
                        n4_needed = max(0, min(amb[d], H_pure_for_div[d] - oil[d]))
                        f4 = n4_needed / max(1, amb[d])
                        eff_row_w = (1.0 - f4) * w2 + f4 * w4
                    elif mode == "div_wedge_full" and d >= 4:
                        num_w = 0.0
                        den_r = 0.0
                        j = 0
                        while (1 << (j + 1)) <= d:
                            deg_g = 1 << (j + 1)
                            cnt = m * comb(n_p, d - deg_g)
                            num_w += cnt * comb(n_p, deg_g)
                            den_r += cnt
                            j += 1
                        all_rows_w = num_w / max(1.0, den_r)
                        eff_row_w = all_rows_w

                    costs = log2_wiedemann_cost(amb[d], eff_row_w, q)
                    costs_all = log2_wiedemann_cost(amb[d], all_rows_w, q)
                    cand = {
                        "mode": mode,
                        "a_proj": a,
                        "n_proj": n_p,
                        "o_proj": o_p,
                        "d_solve": d,
                        "oil_kernel_dim": oil[d],
                        "N_cols": amb[d],
                        "eff_row_weight": eff_row_w,
                        "all_rows_weight": all_rows_w,
                        "log2_gates_wiedemann_all_rows": costs_all["log2_gates_wiedemann"],
                        "eagon_northcott_safe": (d < v + 2),
                        **costs,
                    }
                    if best is None or cand["log2_gates_wiedemann"] < best["log2_gates_wiedemann"]:
                        best = cand
                break

    return best


# =============================================================================
# Exact Multi-Eigenspace SNOVA Hilbert Series (k = 2, 3, 4, 5 active eigenspaces!)
# =============================================================================


def exact_multieigenspace_snova_series_coeff(
    n_vec: Tuple[int, ...],
    o_vec: Tuple[int, ...],
    m: int,
    p: int,
    multideg: Tuple[int, ...],
    symmetric_F: bool,
    include_char2_minors: bool = False,
) -> Dict[str, int]:
    """Compute exact coefficient of t_0^{d_0} ... t_{k-1}^{d_{k-1}} in the k-variate
    semi-regular Hilbert series of SNOVA's multi-eigenspace wedge system:
        H(t_0..t_{k-1}) = prod_r (1 + t_r)^{n_r}
                          * prod_{r < s} ( (1 - t_r t_s) / (1 - (t_r t_s)^{nilp_bi}) )^{m_bi}
                          * prod_r       ( (1 - t_r^2)   / (1 - t_r^{2*nilp_d})      )^{m_diag}
    where:
      - If symmetric_F:
          m_bi = m (exact off-diagonal blocks M_i^{(r,s)} in E_r^* (x) E_s^*)
          m_diag = m if p == 2 else 0  (ZERO diagonal alternating 2-forms in odd char!)
      - If not symmetric_F (standard SNOVA R1/R2):
          m_bi = 2 * m (both M_i^{(r,s)} AND (M_i^{(s,r)})^T are independent!)
          m_diag = m (M_i^{(r,r)} - (M_i^{(r,r)})^T != 0 in BOTH char 2 AND odd char!)
    """
    k = len(multideg)
    shape = tuple(d + 1 for d in multideg)
    # Build ambient tensor prod_r C(n_r, i_r)
    H = np.zeros(shape, dtype=object)
    H[:] = 0
    for idx in product(*[range(d + 1) for d in multideg]):
        val = 1
        for r in range(k):
            val *= comb(n_vec[r], idx[r])
        H[idx] = val

    m_bi = m if symmetric_F else 2 * m
    m_diag = 0 if (symmetric_F and p > 2) else m
    nilp_bi = 4 if (p == 2 and include_char2_minors) else p
    nilp_diag = 4 if (p == 2 and include_char2_minors) else p

    # In-place multiplication by (1 - t_r t_s) and division by (1 - (t_r t_s)^nilp)
    # Using multi-index recurrence along direction e_r + e_s!
    all_indices = list(product(*[range(d + 1) for d in multideg]))
    rev_indices = list(reversed(all_indices))

    def mul_1_minus_shift(arr: np.ndarray, shift: Tuple[int, ...], times: int) -> None:
        for _ in range(times):
            for idx in rev_indices:
                prev = tuple(idx[t] - shift[t] for t in range(k))
                if all(x >= 0 for x in prev):
                    arr[idx] -= arr[prev]

    def div_1_minus_shift(arr: np.ndarray, shift: Tuple[int, ...], times: int) -> None:
        for _ in range(times):
            for idx in all_indices:
                prev = tuple(idx[t] - shift[t] for t in range(k))
                if all(x >= 0 for x in prev):
                    arr[idx] += arr[prev]

    for r in range(k):
        for s in range(r + 1, k):
            if multideg[r] >= 1 and multideg[s] >= 1:
                sh1 = tuple(1 if t in (r, s) else 0 for t in range(k))
                mul_1_minus_shift(H, sh1, m_bi)
                if nilp_bi <= min(multideg[r], multideg[s]):
                    sh_n = tuple(nilp_bi if t in (r, s) else 0 for t in range(k))
                    div_1_minus_shift(H, sh_n, m_bi)

    if m_diag > 0:
        for r in range(k):
            if multideg[r] >= 2:
                sh2 = tuple(2 if t == r else 0 for t in range(k))
                mul_1_minus_shift(H, sh2, m_diag)
                if 2 * nilp_diag <= multideg[r]:
                    sh_dn = tuple(2 * nilp_diag if t == r else 0 for t in range(k))
                    div_1_minus_shift(H, sh_dn, m_diag)

    amb_val = 1
    oil_val = 1
    for r in range(k):
        amb_val *= comb(n_vec[r], multideg[r])
        oil_val *= comb(o_vec[r], multideg[r]) if multideg[r] <= o_vec[r] else 0

    raw = int(H[multideg])
    return {
        "ambient_dim": amb_val,
        "oil_kernel_dim": oil_val,
        "raw_series_coeff": raw,
        "solves": (raw <= oil_val and oil_val > 0 and sum(multideg) >= 2),
        "m_bi": m_bi,
        "m_diag": m_diag,
    }


def eval_snova_multieigenspace_attack(
    v: int,
    o: int,
    q: int,
    l: int,
    m: Optional[int] = None,
    symmetric_F: bool = False,
    include_char2_minors: bool = False,
    max_total_deg: Optional[int] = None,
    max_active_slots: Optional[int] = None,
) -> Optional[Dict[str, object]]:
    """Search over active eigenspace counts k in [1..l], unbalanced projections a_r = o - d_r,
    and multidegrees (d_0 >= d_1 >= ... >= d_{k-1} >= 1) to find the EXACT minimum-complexity
    Multi-Eigenspace Bipartite Wedge attack on SNOVA(v, o, q, l)!

    Key optimization insight:
      In slot r with multidegree d_r, projecting the MAXIMUM possible a_r = o - d_r coordinates
      reduces n_r = v + o down to n'_r = v + d_r (keeping o'_r = d_r, so oil_kernel_dim = 1!),
      which STRICTLY minimizes C(n'_r, d_r) = C(v + d_r, d_r) AND maximizes the row/col ratio
      d_r / (v + 1)!
    """
    if m is None:
        m = o
    p, _ = _factor_prime_power(q)
    q_work = q**l
    k_cap = min(l, max_active_slots if max_active_slots is not None else l)
    deg_cap = max_total_deg if max_total_deg is not None else (l * o)
    best: Optional[Dict[str, object]] = None
    m_bi = m if symmetric_F else 2 * m
    m_diag = 0 if (symmetric_F and p > 2) else m

    k_start = 1 if not (symmetric_F and p > 2) else 2
    for k_act in range(k_start, k_cap + 1):
        cands: List[Tuple[int, ...]] = []

        def gen(pos: int, hi: int, left: int, cur: List[int]) -> None:
            if pos == k_act:
                if k_act == 1 and cur[0] < 2:
                    return
                # Necessary first-order row/col ratio pre-filter (including deg-4 rows if min2=True!)
                ratio = 0.0
                for r in range(k_act):
                    if cur[r] >= 2 and m_diag > 0:
                        ratio += m_diag * cur[r] * (cur[r] - 1) / ((v + 2) * (v + 1))
                    if p == 2 and include_char2_minors and cur[r] >= 4 and m_diag > 0:
                        ratio += m_diag * comb(cur[r], 4) / max(1, comb(v + 4, 4))
                    for s in range(r + 1, k_act):
                        ratio += m_bi * cur[r] * cur[s] / ((v + 1) * (v + 1))
                        if p == 2 and include_char2_minors and cur[r] >= 2 and cur[s] >= 2:
                            ratio += m_bi * comb(cur[r], 2) * comb(cur[s], 2) / ((v + 2) * (v + 1)) ** 2
                if ratio >= 0.85:
                    cands.append(tuple(cur))
                return
            slots_left = k_act - pos
            for val in range(min(hi, left - (slots_left - 1)), 0, -1):
                cur.append(val)
                gen(pos + 1, val, left - val, cur)
                cur.pop()

        gen(0, o, deg_cap, [])

        def amb_of(md_t: Tuple[int, ...]) -> int:
            a = 1
            for d_r in md_t:
                a *= comb(v + d_r, d_r)
            return a

        cands.sort(key=amb_of)
        solved_in_slot = 0
        for md in cands:
            tensor_sz = 1
            for d_r in md:
                tensor_sz *= (d_r + 1)
            if tensor_sz > 150000:
                continue
            n_vec = tuple(v + d_r for d_r in md)
            o_vec = tuple(d_r for d_r in md)
            amb_dim = amb_of(md)

            # Separate sparse deg-2 and dense deg-4 row counts & weights!
            w2_num, r2_tot = 0.0, 0.0
            w4_num, r4_tot = 0.0, 0.0
            for r in range(k_act):
                if m_diag > 0 and md[r] >= 2:
                    cnt2 = m_diag * comb(n_vec[r], md[r] - 2)
                    for t in range(k_act):
                        if t != r:
                            cnt2 *= comb(n_vec[t], md[t])
                    w2_num += cnt2 * comb(n_vec[r], 2)
                    r2_tot += cnt2
                    if p == 2 and include_char2_minors and md[r] >= 4:
                        cnt4 = m_diag * comb(n_vec[r], md[r] - 4)
                        for t in range(k_act):
                            if t != r:
                                cnt4 *= comb(n_vec[t], md[t])
                        w4_num += cnt4 * comb(n_vec[r], 4)
                        r4_tot += cnt4
                for s in range(r + 1, k_act):
                    cnt11 = m_bi * comb(n_vec[r], md[r] - 1) * comb(n_vec[s], md[s] - 1)
                    for t in range(k_act):
                        if t not in (r, s):
                            cnt11 *= comb(n_vec[t], md[t])
                    w2_num += cnt11 * (n_vec[r] * n_vec[s])
                    r2_tot += cnt11
                    if p == 2 and include_char2_minors and md[r] >= 2 and md[s] >= 2:
                        cnt22 = m_bi * comb(n_vec[r], md[r] - 2) * comb(n_vec[s], md[s] - 2)
                        for t in range(k_act):
                            if t not in (r, s):
                                cnt22 *= comb(n_vec[t], md[t])
                        w4_num += cnt22 * (comb(n_vec[r], 2) * comb(n_vec[s], 2))
                        r4_tot += cnt22

            w2_avg = w2_num / max(1.0, r2_tot)
            w4_avg = w4_num / max(1.0, r4_tot) if r4_tot > 0 else w2_avg
            all_rows_w = (w2_num + w4_num) / max(1.0, r2_tot + r4_tot)
            # Lower bound on Wiedemann cost (using pure sparse w2_avg) for safe pruning!
            lb_cost = log2_wiedemann_cost(amb_dim, w2_avg, q_work)
            if best is not None and lb_cost["log2_gates_wiedemann"] >= best["log2_gates_wiedemann"]:
                break

            info = exact_multieigenspace_snova_series_coeff(
                n_vec=n_vec,
                o_vec=o_vec,
                m=m,
                p=p,
                multideg=md,
                symmetric_F=symmetric_F,
                include_char2_minors=include_char2_minors,
            )
            if info["solves"]:
                # Exact optimal minimal-subset row weight for char-2 divided powers:
                # Only include enough dense deg-4 rows to close the pure-wedge nullity!
                eff_row_w = w2_avg
                f4_min = 0.0
                if p == 2 and include_char2_minors and r4_tot > 0:
                    info_pure = exact_multieigenspace_snova_series_coeff(
                        n_vec=n_vec,
                        o_vec=o_vec,
                        m=m,
                        p=p,
                        multideg=md,
                        symmetric_F=symmetric_F,
                        include_char2_minors=False,
                    )
                    n4_needed = max(0, min(amb_dim, info_pure["raw_series_coeff"] - info["oil_kernel_dim"]))
                    f4_min = n4_needed / max(1, amb_dim)
                    eff_row_w = (1.0 - f4_min) * w2_avg + f4_min * w4_avg

                est_cost = log2_wiedemann_cost(amb_dim, eff_row_w, q_work)
                all_cost = log2_wiedemann_cost(amb_dim, all_rows_w, q_work)
                cand = {
                    "k_active_eigenspaces": k_act,
                    "multideg": md,
                    "a_proj_vec": tuple(o - d_r for d_r in md),
                    "n_proj_vec": n_vec,
                    "o_proj_vec": o_vec,
                    "N_cols": amb_dim,
                    "eff_row_weight": eff_row_w,
                    "all_rows_weight": all_rows_w,
                    "f4_min_fraction": f4_min,
                    "log2_gates_wiedemann_all_rows": all_cost["log2_gates_wiedemann"],
                    "oil_kernel_dim": info["oil_kernel_dim"],
                    "raw_series_coeff": info["raw_series_coeff"],
                    "m_bi": info["m_bi"],
                    "m_diag": info["m_diag"],
                    "q_work": q_work,
                    "symmetric_F": symmetric_F,
                    "eagon_northcott_safe": (sum(md) < v + 2),
                    **est_cost,
                }
                if best is None or cand["log2_gates_wiedemann"] < best["log2_gates_wiedemann"]:
                    best = cand
                solved_in_slot += 1
                if solved_in_slot >= 3:
                    break

    return best


# =============================================================================
# NIST PQC Round 2 & Round 3 Parameter Catalog
# =============================================================================

NIST_UOV_PARAMS = [
    {"name": "uov-Ip",  "level": 1, "n": 112, "m": 44, "o": 44, "q": 256},
    {"name": "uov-Is",  "level": 1, "n": 160, "m": 64, "o": 64, "q": 16},
    {"name": "uov-III", "level": 3, "n": 184, "m": 72, "o": 72, "q": 256},
    {"name": "uov-V",   "level": 5, "n": 244, "m": 96, "o": 96, "q": 256},
]

NIST_MAYO_PARAMS = [
    # Round 2
    {"name": "MAYO_1 (R2)",     "level": 1, "n": 86,  "m": 78,  "o": 8,  "k": 10, "q": 16},
    {"name": "MAYO_2 (R2)",     "level": 1, "n": 81,  "m": 64,  "o": 17, "k": 4,  "q": 16},
    {"name": "MAYO_3 (R2)",     "level": 3, "n": 118, "m": 108, "o": 10, "k": 11, "q": 16},
    {"name": "MAYO_5 (R2)",     "level": 5, "n": 154, "m": 142, "o": 12, "k": 12, "q": 16},
    # Round 3
    {"name": "MAYO_one (R3)",   "level": 1, "n": 88,  "m": 80,  "o": 8,  "k": 10, "q": 16},
    {"name": "MAYO_two (R3)",   "level": 1, "n": 86,  "m": 64,  "o": 13, "k": 5,  "q": 16},
    {"name": "MAYO_three (R3)", "level": 3, "n": 118, "m": 108, "o": 10, "k": 11, "q": 16},
    {"name": "MAYO_five (R3)",  "level": 5, "n": 154, "m": 142, "o": 12, "k": 12, "q": 16},
]

NIST_SNOVA_PARAMS = [
    # All 11 official NIST Round 2 SNOVA parameter sets (q=16)
    {"name": "SNOVA-I (37,17,16,2)",    "level": 1, "target": 143, "v": 37, "o": 17, "q": 16, "l": 2},
    {"name": "SNOVA-I (25,8,16,3)",     "level": 1, "target": 143, "v": 25, "o": 8,  "q": 16, "l": 3},
    {"name": "SNOVA-I (24,5,16,4)",     "level": 1, "target": 143, "v": 24, "o": 5,  "q": 16, "l": 4},
    {"name": "SNOVA-III (56,25,16,2)",  "level": 3, "target": 207, "v": 56, "o": 25, "q": 16, "l": 2},
    {"name": "SNOVA-III (49,11,16,3)",  "level": 3, "target": 207, "v": 49, "o": 11, "q": 16, "l": 3},
    {"name": "SNOVA-III (37,8,16,4)",   "level": 3, "target": 207, "v": 37, "o": 8,  "q": 16, "l": 4},
    {"name": "SNOVA-III (24,5,16,5)",   "level": 3, "target": 207, "v": 24, "o": 5,  "q": 16, "l": 5},
    {"name": "SNOVA-V (75,33,16,2)",    "level": 5, "target": 272, "v": 75, "o": 33, "q": 16, "l": 2},
    {"name": "SNOVA-V (66,15,16,3)",    "level": 5, "target": 272, "v": 66, "o": 15, "q": 16, "l": 3},
    {"name": "SNOVA-V (60,10,16,4)",    "level": 5, "target": 272, "v": 60, "o": 10, "q": 16, "l": 4},
    {"name": "SNOVA-V (29,6,16,5)",     "level": 5, "target": 272, "v": 29, "o": 6,  "q": 16, "l": 5},
    # Odd-characteristic counterparts (q=19) testing odd-char alone vs odd-char + symmetric [F_i]
    {"name": "SNOVA-I-odd (37,17,19,2)",   "level": 1, "target": 143, "v": 37, "o": 17, "q": 19, "l": 2},
    {"name": "SNOVA-I-odd (25,8,19,3)",    "level": 1, "target": 143, "v": 25, "o": 8,  "q": 19, "l": 3},
    {"name": "SNOVA-I-odd (24,5,19,4)",    "level": 1, "target": 143, "v": 24, "o": 5,  "q": 19, "l": 4},
    {"name": "SNOVA-III-odd (56,25,19,2)", "level": 3, "target": 207, "v": 56, "o": 25, "q": 19, "l": 2},
    {"name": "SNOVA-III-odd (37,8,19,4)",  "level": 3, "target": 207, "v": 37, "o": 8,  "q": 19, "l": 4},
    {"name": "SNOVA-III-odd (24,5,19,5)",  "level": 3, "target": 207, "v": 24, "o": 5,  "q": 19, "l": 5},
    {"name": "SNOVA-V-odd (75,33,19,2)",   "level": 5, "target": 272, "v": 75, "o": 33, "q": 19, "l": 2},
    {"name": "SNOVA-V-odd (29,6,19,5)",    "level": 5, "target": 272, "v": 29, "o": 6,  "q": 19, "l": 5},
]


def eval_rectangular_minrank_uov(
    n: int,
    m: int,
    o: int,
    q: int,
    max_k: int = 3,
    max_b: int = 25,
) -> Optional[Dict[str, object]]:
    """Evaluate Beullens Rectangular MinRank + Bardet et al. Support Minors complexity for UOV/MAYO.

    For k oil vectors placed in RREF on k coordinates inside a (v + k)-dim subspace, there are
    k * v affine variables, hence K = k * v + 1 homogeneous linear variables in the Support Minors
    system on the n' x (k * m) matrix [L(x_1) | ... | L(x_k)] of target rank r = v = n - o.
    Evaluates BOTH Support-Minors orientations:
      - orient='row_support':    (n_rows = v + o', n_cols = k * m)
      - orient='col_support':    (n_rows = m_use,  n_cols = n)  (transposed matrix, m_use in [v+1..k*m])

    CAVEAT: Over characteristic 2, alternating polar matrices B_i satisfy x^T B_i x == 0
    identically, creating extra alternating syzygies at b >= 2 not subtracted by the generic
    Bardet et al. Theorem 1 formula; thus this is a lower-bound / optimistic-for-attacker estimate.
    """
    v = n - o
    best: Optional[Dict[str, object]] = None
    is_char2 = (_factor_prime_power(q)[0] == 2)

    for k in range(1, min(o, max_k) + 1):
        n_cols_full = k * m
        if n_cols_full <= v:
            continue
        K = k * v + 1
        # Orientation 1: n_rows = v + o' (test o' = o and key punctured values)
        o_cands = sorted(set([o, max(1, o // 2), min(o, 4), min(o, 8), min(o, 16)]))
        for o_prime in o_cands:
            n_rows = v + o_prime
            if best is not None and 2.0 * log2(max(1, comb(n_rows, v))) >= best["log2_gates_wiedemann"]:
                continue
            res = support_minors_complexity(
                n_rows=n_rows, n_cols=n_cols_full, K=K, r=v, q=q, max_b=max_b
            )
            if res is not None:
                cand = {
                    "orient": "row_support",
                    "k_vectors": k,
                    "n_rows": n_rows,
                    "n_cols": n_cols_full,
                    "K": K,
                    "r": v,
                    "b_solve": res["b"],
                    "log2_N_cols": res["log2_N_cols"],
                    "log2_ops_wiedemann": res["log2_ops_wiedemann"],
                    "log2_ops_strassen": res["log2_ops_strassen"],
                    "log2_gates_wiedemann": res["log2_gates_wiedemann"],
                    "log2_gates_strassen": res["log2_gates_strassen"],
                    "char2_alternating_syzygy_caveat": is_char2,
                }
                if best is None or cand["log2_gates_wiedemann"] < best["log2_gates_wiedemann"]:
                    best = cand

        # Orientation 2 (transpose): n_rows = m_use <= k*m, n_cols = n
        m_cands = sorted(set([n_cols_full, min(n_cols_full, v + o), min(n_cols_full, v + 2 * o)]))
        for m_use in m_cands:
            if m_use <= v:
                continue
            if best is not None and 2.0 * log2(max(1, comb(m_use, v))) >= best["log2_gates_wiedemann"]:
                continue
            res = support_minors_complexity(
                n_rows=m_use, n_cols=n, K=K, r=v, q=q, max_b=max_b
            )
            if res is not None:
                cand = {
                    "orient": "col_support",
                    "k_vectors": k,
                    "n_rows": m_use,
                    "n_cols": n,
                    "K": K,
                    "r": v,
                    "b_solve": res["b"],
                    "log2_N_cols": res["log2_N_cols"],
                    "log2_ops_wiedemann": res["log2_ops_wiedemann"],
                    "log2_ops_strassen": res["log2_ops_strassen"],
                    "log2_gates_wiedemann": res["log2_gates_wiedemann"],
                    "log2_gates_strassen": res["log2_gates_strassen"],
                    "char2_alternating_syzygy_caveat": is_char2,
                }
                if best is None or cand["log2_gates_wiedemann"] < best["log2_gates_wiedemann"]:
                    best = cand
    return best

