"""Master reproducible experiment driver for Code-Based ISD & LWE/Subset-Sum FMM+NNS research.

Runs all 5 experimental pillars and writes structured JSON to results/code_isd_fmm_results.json:
  1. Published baseline verification (ISD HD & FD; Subset-Sum HS/HGJ/BCJ; May 2021 Binary/Ternary LWE)
  2. Exact NNS primitive comparison (Spherical & Uniform Hamming: Pure LSF vs Hybrid LSF+KKK FMM
     across square vs rectangular MM, omega = 2.371339 / 2.25 / 2.0, exact linear-degree Krawtchouk
     vs rotated SimHash vs ideal large-d limit)
  3. Track 1: Code-Based ISD audit + joint re-optimization across HD worst-case, FD worst-case,
     low-rate FD GV, high-error / LPN decoding, and memory-constrained ISD
  4. Track 2: Combinatorial / Representation-Tree attacks on Subset-Sum and Binary/Ternary LWE & NTRU
     (unconstrained and memory-constrained), with both direct audit and joint re-optimization
  5. Synthetic toy-dimension empirical verification (Kronecker group sketch orthogonality,
     p-biased moment blowup + orthogonal rotation fix, and finite-d LSF probability conservation)
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

from .entropy import gv_distance, h2
from .isd_baselines import (
    bjmm_depth2,
    bjmm_depth3,
    both_may_all_nns,
    both_may_depth3,
    dumer,
    may_ozerov,
    mmt,
    prange,
    stern,
    worst_case_over_rate,
)
from .isd_fmm import audit_queries_directly, compare_isd_with_fmm
from .lwe_subset_sum import (
    _ternary_space,
    lwe_may2021,
    lwe_odlyzko,
    rep_tree_attack,
    subset_sum_bcj,
    subset_sum_hgj,
    subset_sum_hs,
)
from .nns_models import (
    MM_225_RECT,
    MM_225_SQUARE,
    MM_IDEAL_200,
    MM_PROVEN_RECT,
    MM_PROVEN_SQUARE,
    OMEGA_9_4,
    OMEGA_PROVEN,
    hamming_marginal_slope,
    hamming_nns_hybrid,
    kkk_threshold_rho,
    spherical_nns_hybrid,
)
from .toy_empirical import (
    verify_bucket_moment_blowup_and_fix,
    verify_hamming_lsf_conservation,
    verify_kronecker_group_sketch,
)


def _clean_json(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return _clean_json(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def run_pillar_1_baselines() -> dict[str, Any]:
    """Reproduce all published ISD, Subset-Sum, and May 2021 LWE baselines."""
    print("\n================ PILLAR 1: PUBLISHED BASELINE VERIFICATION ================")
    isd_table: dict[str, dict[str, Any]] = {"half": {}, "full": {}}
    rate_grids = {
        "half": [0.44, 0.455, 0.465, 0.47, 0.48],
        "full": [0.41, 0.42, 0.43, 0.44, 0.45],
    }
    for mode in ("half", "full"):
        print(f"\n--- ISD {mode.upper()}-distance worst-case ---")
        for label, fn in [
            ("Prange", prange),
            ("Stern", stern),
            ("Dumer", dumer),
            ("MMT", mmt),
            ("BJMM-2", bjmm_depth2),
            ("BJMM-3", bjmm_depth3),
            ("May-Ozerov", lambda R, w: may_ozerov(R, w, maxiter=300)),
            ("Both-May-3", lambda R, w: both_may_depth3(R, w, maxiter=350)),
            ("BM-AllNNS", lambda R, w: both_may_all_nns(R, w, maxiter=450)),
        ]:
            # Evaluate on peak bracket (and only 2 rates for 10D BM-AllNNS around known peak)
            rlist = ([0.46, 0.47] if mode == "half" else [0.42, 0.43]) if label == "BM-AllNNS" else rate_grids[mode]
            best_wc = None
            for R in rlist:
                d_gv = gv_distance(R)
                w = d_gv if mode == "full" else 0.5 * d_gv
                res = fn(R, w)
                if best_wc is None or res.time_exp > best_wc.time_exp:
                    best_wc = res
            assert best_wc is not None
            isd_table[mode][label] = {
                "time_exp": best_wc.time_exp,
                "mem_exp": best_wc.mem_exp,
                "rate": best_wc.rate,
                "weight": best_wc.weight,
                "nns_queries": best_wc.nns_queries,
            }
            print(f"  {label:12s}: T = {best_wc.time_exp:.6f}, M = {best_wc.mem_exp:.6f} (R={best_wc.rate:.4f})")

    print("\n--- Subset-Sum (d = 1) baselines ---")
    ss_table = {}
    for res in [subset_sum_hs(), subset_sum_hgj(), subset_sum_bcj(3), subset_sum_bcj(4)]:
        ss_table[res.algorithm] = {"time_exp": res.time_exp, "mem_exp": res.mem_exp}
        print(f"  {res.algorithm:16s}: T = {res.time_exp:.6f}, M = {res.mem_exp:.6f}")

    print("\n--- May (CRYPTO 2021) Binary & Ternary LWE baselines ---")
    lwe_table = []
    for kind, ws in [("binary", [0.50, 0.25, 0.15, 0.10]), ("ternary", [2.0 / 3.0, 0.50, 0.30, 0.20, 0.10])]:
        for w in ws:
            od = lwe_odlyzko(kind, w)
            m3 = lwe_may2021(kind, w, depth=3)
            m4 = lwe_may2021(kind, w, depth=4)
            row = {
                "kind": kind,
                "weight": w,
                "S_exp": od.key_space_exp,
                "odlyzko_over_S": 0.5,
                "may21_d3_T": m3.time_exp,
                "may21_d3_over_S": m3.time_over_S,
                "may21_d4_T": m4.time_exp,
                "may21_d4_over_S": m4.time_over_S,
            }
            lwe_table.append(row)
            print(
                f"  {kind:7s} w={w:.3f} (S={od.key_space_exp:.4f}): "
                f"d3=S^{m3.time_over_S:.5f}, d4=S^{m4.time_over_S:.5f}"
            )

    return {"isd": isd_table, "subset_sum": ss_table, "lwe_may2021": lwe_table}


def run_pillar_2_nns_primitive() -> dict[str, Any]:
    """Compare pure LSF vs Hybrid LSF+KKK FMM across spherical & uniform Hamming NNS."""
    print("\n================ PILLAR 2: NNS PRIMITIVE AUDIT (EXACT LINEAR-DEGREE vs IDEAL) ================")
    mm_list = [MM_PROVEN_SQUARE, MM_PROVEN_RECT, MM_225_SQUARE, MM_225_RECT, MM_IDEAL_200]
    sph_rows = []
    for rho in [0.50, 0.45, 0.40, 0.36, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10]:
        mu = -0.5 * math.log2(1.0 - rho * rho)
        entry: dict[str, Any] = {"rho": rho, "mu": mu}
        for mm in mm_list:
            r_id = spherical_nns_hybrid(mu, rho, mm=mm, sketch_model="ideal_large_d")
            r_ex = spherical_nns_hybrid(mu, rho, mm=mm, sketch_model="exact_krawtchouk")
            r_sm = spherical_nns_hybrid(mu, rho, mm=mm, sketch_model="simhash_exact")
            entry["pure_lsf"] = r_id.lsf_only_time
            entry[mm.name] = {
                "ideal_gain": r_id.improvement,
                "exact_gain": r_ex.improvement,
                "exact_theta": r_ex.theta_deg,
                "exact_g": r_ex.g_group,
                "simhash_gain": r_sm.improvement,
            }
        sph_rows.append(entry)
        print(
            f"  Spherical rho={rho:.2f}: pure={entry['pure_lsf']:.5f} | "
            f"2.371_sq(id={entry['proven_sq_2.371339']['ideal_gain']:.2e}, ex={entry['proven_sq_2.371339']['exact_gain']:.2e}) | "
            f"2.371_rect(ex={entry['proven_rect_2.371339']['exact_gain']:.2e}) | "
            f"2.25_rect(id={entry['omega_2.25_rect']['ideal_gain']:.2e}, ex={entry['omega_2.25_rect']['exact_gain']:.2e})"
        )

    ham_rows = []
    for gamma in [0.25, 0.30, 0.33, 0.35, 0.38, 0.40, 0.42, 0.45]:
        rho = 1.0 - 2.0 * gamma
        lam = 1.0 - h2(gamma)
        entry = {"gamma": gamma, "rho": rho, "lam": lam}
        for mm in mm_list:
            r_id = hamming_nns_hybrid(lam, gamma, mm=mm, sketch_model="ideal_large_d")
            r_ex = hamming_nns_hybrid(lam, gamma, mm=mm, sketch_model="exact_krawtchouk")
            r_sm = hamming_nns_hybrid(lam, gamma, mm=mm, sketch_model="simhash_exact")
            entry["pure_lsf"] = r_id.lsf_only_time
            entry[mm.name] = {
                "ideal_gain": r_id.improvement,
                "exact_gain": r_ex.improvement,
                "exact_theta": r_ex.theta_deg,
                "simhash_gain": r_sm.improvement,
            }
        ham_rows.append(entry)
        print(
            f"  Hamming gam={gamma:.2f} (rho={rho:.2f}): pure={entry['pure_lsf']:.5f} | "
            f"2.371_rect(id={entry['proven_rect_2.371339']['ideal_gain']:.2e}, ex={entry['proven_rect_2.371339']['exact_gain']:.2e}) | "
            f"2.25_rect(id={entry['omega_2.25_rect']['ideal_gain']:.2e}, ex={entry['omega_2.25_rect']['exact_gain']:.2e})"
        )

    return {
        "thresholds": {
            "rho_star_proven_2.371339": kkk_threshold_rho(OMEGA_PROVEN),
            "rho_star_omega_2.25": kkk_threshold_rho(OMEGA_9_4),
        },
        "spherical_saturated": sph_rows,
        "hamming_balanced": ham_rows,
    }


def run_pillar_3_isd_fmm() -> dict[str, Any]:
    """Full Code-Based ISD audit + joint re-optimization across all regimes."""
    print("\n================ PILLAR 3: CODE-BASED ISD + HYBRID LSF/FMM ================")
    regimes = [
        ("HD_worst_R0.46", 0.46, 0.5 * gv_distance(0.46), None),
        ("FD_worst_R0.42", 0.42, gv_distance(0.42), None),
        ("McEliece_R0.78_w0.018", 0.78, 0.018, None),
        ("HQC_BIKE_R0.50_w0.020", 0.50, 0.020, None),
        ("FD_R0.25", 0.25, gv_distance(0.25), None),
        ("FD_R0.15", 0.15, gv_distance(0.15), None),
        ("FD_R0.10", 0.10, gv_distance(0.10), None),
        ("FD_R0.05", 0.05, gv_distance(0.05), None),
        ("FD_R0.03", 0.03, gv_distance(0.03), None),
        ("LPN_R0.05_w0.42", 0.05, 0.42, None),
        ("LPN_R0.10_w0.35", 0.10, 0.35, None),
        ("LPN_R0.10_w0.40", 0.10, 0.40, None),
        ("LPN_R0.15_w0.35", 0.15, 0.35, None),
        ("LPN_R0.20_w0.35", 0.20, 0.35, None),
        ("LPN_R0.20_w0.40", 0.20, 0.40, None),
        ("FD_R0.42_M0.04", 0.42, gv_distance(0.42), 0.04),
        ("FD_R0.05_M0.015", 0.05, gv_distance(0.05), 0.015),
        ("LPN_R0.10_w0.35_M0.025", 0.10, 0.35, 0.025),
    ]

    direct_rows = []
    for name, R, w, mlim in regimes:
        bm = both_may_depth3(R, w, mem_limit=mlim, maxiter=350)
        row: dict[str, Any] = {
            "regime": name,
            "rate": R,
            "weight": w,
            "mem_limit": mlim,
            "bm3_pure_time": bm.time_exp,
            "bm3_pure_mem": bm.mem_exp,
            "audits": {},
        }
        print(f"\n  [{name}] R={R:.2f} w={w:.4f} M_lim={mlim}: BM3_pure T={bm.time_exp:.6f} M={bm.mem_exp:.5f}")
        for mm in [MM_PROVEN_SQUARE, MM_PROVEN_RECT, MM_225_SQUARE, MM_225_RECT, MM_IDEAL_200]:
            aud_id = audit_queries_directly(bm.nns_queries, mm, "ideal_large_d")
            aud_ex = audit_queries_directly(bm.nns_queries, mm, "exact_krawtchouk")
            aud_sm = audit_queries_directly(bm.nns_queries, mm, "simhash_exact")
            row["audits"][mm.name] = {
                "ideal_large_d": aud_id,
                "exact_krawtchouk": aud_ex,
                "simhash_exact": aud_sm,
            }
        # Print concise summary for key MM configs
        for q_idx in range(len(bm.nns_queries)):
            q_pr = row["audits"]["proven_rect_2.371339"]["exact_krawtchouk"][q_idx]
            q_pr_id = row["audits"]["proven_rect_2.371339"]["ideal_large_d"][q_idx]
            q_225 = row["audits"]["omega_2.25_rect"]["exact_krawtchouk"][q_idx]
            q_225_id = row["audits"]["omega_2.25_rect"]["ideal_large_d"][q_idx]
            print(
                f"    L{int(q_pr['level'])}: rho={q_pr['rho']:.3f}, slope={q_pr['marginal_lsf_slope']:.4f} | "
                f"2.371_rect(id={q_pr_id['delta_total_n']:.2e}, ex={q_pr['delta_total_n']:.2e}) | "
                f"2.25_rect(id={q_225_id['delta_total_n']:.2e}, ex={q_225['delta_total_n']:.2e})"
            )
        direct_rows.append(row)

    # Full joint re-optimization on key active regimes (verifying true end-to-end ISD exponent delta!)
    print("\n--- Joint Re-Optimization of Both-May-3 + Hybrid LSF+FMM ---")
    joint_rows = []
    joint_cases = [
        ("FD_worst_R0.42", 0.42, gv_distance(0.42), None),
        ("FD_R0.05", 0.05, gv_distance(0.05), None),
        ("LPN_R0.05_w0.42", 0.05, 0.42, None),
        ("LPN_R0.10_w0.40", 0.10, 0.40, None),
        ("LPN_R0.20_w0.35", 0.20, 0.35, None),
    ]
    for name, R, w, mlim in joint_cases:
        prev_params: dict[str, dict[str, float]] = {}
        for mm, sm in [
            (MM_PROVEN_RECT, "exact_krawtchouk"),
            (MM_PROVEN_RECT, "ideal_large_d"),
            (MM_225_RECT, "exact_krawtchouk"),
            (MM_225_RECT, "ideal_large_d"),
        ]:
            cmp = compare_isd_with_fmm(
                regime=name, rate=R, weight=w, mm=mm, sketch_model=sm,
                algorithm="Both-May-3", mem_limit=mlim, reoptimize=True, maxiter=200,
                extra_init_params=prev_params.get(sm),
            )
            if cmp.fmm_params is not None:
                prev_params[sm] = cmp.fmm_params
            joint_rows.append(dataclasses.asdict(cmp))
            print(
                f"  [{name:16s}] {mm.name:20s} ({sm:16s}): "
                f"pure={cmp.pure_time:.6f} -> fmm={cmp.fmm_time:.6f} (delta={cmp.delta_time:+.6e})"
            )

    return {"direct_audit": direct_rows, "joint_reopt": joint_rows}


def run_pillar_4_lwe_subset_sum() -> dict[str, Any]:
    """Full Track 2 audit + joint re-optimization for Subset-Sum & Binary/Ternary LWE/NTRU."""
    print("\n================ PILLAR 4: SUBSET-SUM & BINARY/TERNARY LWE / NTRU ================")
    cases = [
        ("SubsetSum_d1", 0.5, 0.0, 1.0, 4, None),
        ("SubsetSum_d1_M0.265", 0.5, 0.0, 1.0, 4, 0.265),
        ("TernaryLWE_w0.667", 1.0 / 3.0, 1.0 / 3.0, _ternary_space(1.0 / 3.0, 1.0 / 3.0), 4, None),
        ("TernaryLWE_w0.500_NTRU", 0.25, 0.25, _ternary_space(0.25, 0.25), 4, None),
        ("TernaryLWE_w0.300", 0.15, 0.15, _ternary_space(0.15, 0.15), 4, None),
        ("TernaryLWE_w0.200", 0.10, 0.10, _ternary_space(0.10, 0.10), 4, None),
        ("TernaryLWE_w0.667_M0.375", 1.0 / 3.0, 1.0 / 3.0, _ternary_space(1.0 / 3.0, 1.0 / 3.0), 4, 0.375),
        ("TernaryLWE_w0.500_M0.340", 0.25, 0.25, _ternary_space(0.25, 0.25), 4, 0.340),
        ("BinaryLWE_w0.350", 0.35, 0.0, _ternary_space(0.35, 0.0), 4, None),
        ("BinaryLWE_w0.250", 0.25, 0.0, _ternary_space(0.25, 0.0), 4, None),
        ("BinaryLWE_w0.250_M0.220", 0.25, 0.0, _ternary_space(0.25, 0.0), 4, 0.220),
        ("BinaryLWE_w0.150", 0.15, 0.0, _ternary_space(0.15, 0.0), 4, None),
    ]

    rows = []
    for name, p0, m0, mod, depth, mlim in cases:
        r_base = rep_tree_attack(p0, m0, mod, depth=depth, use_lsf=False, use_fmm=False, mem_limit=mlim, name="Base", problem=name, maxiter=300)
        r_lsf = rep_tree_attack(p0, m0, mod, depth=depth, use_lsf=True, use_fmm=False, mem_limit=mlim, name="PureLSF", problem=name, maxiter=300)
        print(
            f"\n  [{name}] S={r_base.key_space_exp:.4f} (M_lim={mlim}): "
            f"Base={r_base.time_exp:.6f} (S^{r_base.time_over_S:.5f}) | "
            f"PureLSF={r_lsf.time_exp:.6f} (S^{r_lsf.time_over_S:.5f}, M={r_lsf.mem_exp:.5f})"
        )
        level_audits = []
        for a in r_lsf.merge_audits:
            mu_b = a["mu_bucket"]
            rho = a["rho_best"]
            if mu_b > 1e-6 and rho > 1e-6:
                s = 2.0 ** (-2.0 * mu_b)
                slope = (2.0 * s) / (2.0 * s - (1.0 - rho)) if 2.0 * s > 1.0 - rho else 99.0
                la: dict[str, Any] = {
                    "level": int(a["level"]),
                    "L_in": a["L_in"],
                    "mu_b": mu_b,
                    "rho_best": rho,
                    "rho_signed": a["rho_signed"],
                    "rho_abs": a["rho_abs"],
                    "slope": slope,
                    "t_lsf": a["t_lsf"],
                    "is_bottleneck": abs(a["t_lsf"] - r_lsf.time_exp) < 2e-3,
                    "fmm": {},
                }
                for mm in [MM_PROVEN_SQUARE, MM_PROVEN_RECT, MM_225_SQUARE, MM_225_RECT, MM_IDEAL_200]:
                    h_id = spherical_nns_hybrid(mu_b, rho, mm=mm, sketch_model="ideal_large_d")
                    h_ex = spherical_nns_hybrid(mu_b, rho, mm=mm, sketch_model="exact_krawtchouk")
                    h_sm = spherical_nns_hybrid(mu_b, rho, mm=mm, sketch_model="simhash_exact")
                    la["fmm"][mm.name] = {
                        "ideal_gain": h_id.improvement,
                        "exact_gain": h_ex.improvement,
                        "exact_theta": h_ex.theta_deg,
                        "exact_g": h_ex.g_group,
                        "simhash_gain": h_sm.improvement,
                    }
                level_audits.append(la)
                print(
                    f"    L{la['level']} (bn={la['is_bottleneck']}): mu_b={mu_b:.5f}, rho={rho:.4f}, slope={slope:.4f} | "
                    f"2.371_rect(id={la['fmm']['proven_rect_2.371339']['ideal_gain']:.2e}, ex={la['fmm']['proven_rect_2.371339']['exact_gain']:.2e}) | "
                    f"2.25_rect(id={la['fmm']['omega_2.25_rect']['ideal_gain']:.2e}, ex={la['fmm']['omega_2.25_rect']['exact_gain']:.2e})"
                )

        # Joint re-optimization on key active cases!
        joint_fmm = {}
        if name in ("SubsetSum_d1", "TernaryLWE_w0.667", "TernaryLWE_w0.500_NTRU", "BinaryLWE_w0.250", "TernaryLWE_w0.667_M0.375", "BinaryLWE_w0.250_M0.220"):
            for mm, sm in [
                (MM_PROVEN_RECT, "exact_krawtchouk"),
                (MM_PROVEN_RECT, "ideal_large_d"),
                (MM_225_RECT, "exact_krawtchouk"),
                (MM_225_RECT, "ideal_large_d"),
            ]:
                r_fmm = rep_tree_attack(
                    p0, m0, mod, depth=depth, use_lsf=True, use_fmm=True,
                    mm=mm, sketch_model=sm, mem_limit=mlim,
                    name=f"FMM({mm.name},{sm})", problem=name, maxiter=160,
                    init_params=r_lsf.params,
                )
                eff_t = min(r_fmm.time_exp, r_lsf.time_exp)
                eff_m = r_fmm.mem_exp if r_fmm.time_exp < r_lsf.time_exp else r_lsf.mem_exp
                key = f"{mm.name}__{sm}"
                joint_fmm[key] = {
                    "time_exp": eff_t,
                    "mem_exp": eff_m,
                    "time_over_S": eff_t / r_base.key_space_exp,
                    "delta_vs_lsf": r_lsf.time_exp - eff_t,
                    "delta_over_S": (r_lsf.time_exp - eff_t) / r_base.key_space_exp,
                }
                print(
                    f"    [JOINT {key:36s}]: T={eff_t:.6f} (S^{eff_t/r_base.key_space_exp:.5f}, delta={r_lsf.time_exp - eff_t:+.6e})"
                )

        rows.append(
            {
                "case": name,
                "S_exp": r_base.key_space_exp,
                "mem_limit": mlim,
                "base_time": r_base.time_exp,
                "base_mem": r_base.mem_exp,
                "base_over_S": r_base.time_over_S,
                "lsf_time": r_lsf.time_exp,
                "lsf_mem": r_lsf.mem_exp,
                "lsf_over_S": r_lsf.time_over_S,
                "level_audits": level_audits,
                "joint_fmm": joint_fmm,
            }
        )
    return {"cases": rows}


def run_pillar_5_toy_empirical() -> dict[str, Any]:
    """Run synthetic toy-dimension empirical verification suite."""
    print("\n================ PILLAR 5: SYNTHETIC TOY-DIMENSION EMPIRICAL VERIFICATION ================")
    k_low = verify_kronecker_group_sketch(d=128, m_list=256, group_size=8, t_half=2, d1=32, gamma=0.25, n_trials=20)
    k_hi = verify_kronecker_group_sketch(d=128, m_list=256, group_size=4, t_half=1, d1=64, gamma=0.10, n_trials=20)
    bucket = verify_bucket_moment_blowup_and_fix(d=256, alpha_bucket=0.25, gamma_pair=0.25, t_deg=4, n_samples=2500)
    cons = verify_hamming_lsf_conservation(d=24, w_alpha=6, w_gamma=6, n_filters=250000)

    print(f"  Kronecker low-SNR (t=4, gam=0.25): bg_var_ratio={k_low.empirical_bg_var_ratio:.4f}, sig={k_low.empirical_signal_mean:.2f} vs theo {k_low.theoretical_signal:.2f}")
    print(f"  Kronecker hi-SNR  (t=2, gam=0.10): bg_var_ratio={k_hi.empirical_bg_var_ratio:.4f}, sig={k_hi.empirical_signal_mean:.2f} vs theo {k_hi.theoretical_signal:.2f}, recovery={k_hi.planted_recovery_rate:.2%}")
    print(f"  Bucket blowup: p-biased sig_var={bucket.pbiased_emp_sig_var_per_coord:.3f} (theo {bucket.pbiased_theo_v2_pow_t:.3f}) -> rotated SimHash={bucket.rotated_simhash_sig_var_per_coord:.3f}, clipped={bucket.rotated_clipped_sig_var_per_coord:.3f} (rho={bucket.rotated_clipped_rho_emp:.3f} vs {bucket.rho_res:.3f})")
    print(f"  LSF conservation (250k trials): p1={cons['p1_emp']:.6f} vs {cons['p1_exact']:.6f} (err={cons['p1_rel_err']:.2%}), p2={cons['p2_emp']:.6f} vs {cons['p2_exact']:.6f} (err={cons['p2_rel_err']:.2%})")

    return {
        "kronecker_low_snr": dataclasses.asdict(k_low),
        "kronecker_high_snr": dataclasses.asdict(k_hi),
        "bucket_moment_audit": dataclasses.asdict(bucket),
        "lsf_conservation": cons,
    }


def main() -> None:
    out = {
        "pillar_1_baselines": run_pillar_1_baselines(),
        "pillar_2_nns_primitive": run_pillar_2_nns_primitive(),
        "pillar_3_isd_fmm": run_pillar_3_isd_fmm(),
        "pillar_4_lwe_subset_sum": run_pillar_4_lwe_subset_sum(),
        "pillar_5_toy_empirical": run_pillar_5_toy_empirical(),
    }
    out_path = Path("results/code_isd_fmm_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_clean_json(out), indent=2))
    print(f"\nSaved complete reproducible results to {out_path}")


if __name__ == "__main__":
    main()
