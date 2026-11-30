"""End-to-end verifiable experiment suite for UOV, MAYO, and SNOVA structural cryptanalysis.

Generates:
  results/multivariate_cryptanalysis_results.json
containing:
  1. Live finite-field Macaulay rank/nullity vs Hilbert series verification logs
  2. Live end-to-end Oil-subspace recovery proofs (exact subspace match + P_i(O) == 0)
  3. Exact syzygy discovery verifications (Eagon-Northcott UOV deg-(v+2) syzygy,
     Frobenius-boundary syzygy x_j^2 P_i^2 == 0 in R^{(4,3)}, char-2 vs odd-char
     bipartite nilpotency theorem, Support Minors char-2 alternating kernel projection)
  4. MAYO whipped-map polar-cancellation & key-recovery sufficiency verification
  5. Complete NIST Round 2 & Round 3 parameter-margin tables for UOV, MAYO, and SNOVA
     (comparing Ran Wedge, Merz-Ran Divided-Power, Furue-Ikematsu R^{(p^l)},
      Frobenius-filtered R^{(4,2)}, Rectangular MinRank + Support Minors, and
      SNOVA Multi-Eigenspace Bipartite Wedge in char 2 & odd char, sym=False & sym=True).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

from .finite_field import GF
from .schemes import generate_mayo, generate_snova, generate_uov
from .exterior_algebra import (
    build_wedge_macaulay_matrix,
    extract_oil_subspace_from_wedge_kernel,
    theoretical_wedge_hilbert_series,
)
from .truncated_rings import (
    build_truncated_macaulay_matrix,
    extract_oil_subspace_from_truncated_kernel,
    theoretical_truncated_hilbert_series,
)
from .snova_eigenspace import (
    build_snova_multieigenspace_wedge_matrix,
    extract_snova_oil_from_multieigenspace_kernel,
    theoretical_bipartite_snova_hilbert_series,
)
from .minrank_reconciliation import (
    solve_toy_uov_via_support_minors,
    verify_rectangular_minrank_drop,
)
from .mayo_whipping import analyze_whipped_polar_cancellation
from .complexity import (
    NIST_MAYO_PARAMS,
    NIST_SNOVA_PARAMS,
    NIST_UOV_PARAMS,
    eval_rectangular_minrank_uov,
    eval_snova_multieigenspace_attack,
    eval_uov_truncated_attack,
    exact_multieigenspace_snova_series_coeff,
)


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(x) for x in obj]
    return obj


def run_live_toy_verifications() -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. UOV Wedge Attack (char 2) + Divided-Power check
    uov1 = generate_uov(q=16, n=7, m=5, o=3, seed=42)
    F1 = uov1.field
    th_w = theoretical_wedge_hilbert_series(7, 5, 3, max_deg=4, include_divided_square=False)
    M3, cols3 = build_wedge_macaulay_matrix(F1, 7, 3, uov1.B_mats)
    rk3 = F1.rank(M3)
    K3 = F1.nullspace(M3)
    O_rec3 = extract_oil_subspace_from_wedge_kernel(F1, 7, 3, K3, cols3)
    ok3, msg3 = uov1.verify(O_rec3)
    out["uov_wedge_char2"] = {
        "params": {"q": 16, "n": 7, "m": 5, "o": 3, "d": 3},
        "matrix_shape": list(M3.shape),
        "observed_rank": rk3,
        "observed_nullity": M3.shape[1] - rk3,
        "predicted_nullity": th_w[3]["predicted_nullity"],
        "oil_kernel_dim": th_w[3]["oil_kernel_dim"],
        "exact_subspace_match": F1.subspace_equal(O_rec3, uov1.O_basis),
        "verify_ok": ok3,
        "verify_msg": msg3,
    }

    # 2. MAYO-like overdetermined UOV: R^{(2)} FAILS, R^{(4,2)} BEATS full R^{(4)} in matrix size!
    frob_comp = []
    for (n, m, o) in [(5, 6, 2), (6, 8, 2), (7, 10, 2)]:
        uov_m = generate_uov(q=16, n=n, m=m, o=o, seed=11)
        Fm = uov_m.field
        # R^{(2)} at d=o=2 fails
        M_r2, _ = build_truncated_macaulay_matrix(Fm, n, 2, uov_m.P_mats, max_exp=2, frob_weight_bound=1)
        null_r2 = M_r2.shape[1] - Fm.rank(M_r2)
        # R^{(4, 2)} at d=4 recovers exact Oil space!
        M_f2, cols_f2 = build_truncated_macaulay_matrix(Fm, n, 4, uov_m.P_mats, max_exp=4, frob_weight_bound=2)
        rk_f2 = Fm.rank(M_f2)
        K_f2 = Fm.nullspace(M_f2)
        O_f2 = extract_oil_subspace_from_truncated_kernel(Fm, n, 4, K_f2, cols_f2, max_exp=4, frob_weight_bound=2)
        # Full R^{(4)} at d=4
        M_r4, cols_r4 = build_truncated_macaulay_matrix(Fm, n, 4, uov_m.P_mats, max_exp=4, frob_weight_bound=None)
        rk_r4 = Fm.rank(M_r4)
        K_r4 = Fm.nullspace(M_r4)
        O_r4 = extract_oil_subspace_from_truncated_kernel(Fm, n, 4, K_r4, cols_r4, max_exp=4, frob_weight_bound=None)
        frob_comp.append({
            "params": {"q": 16, "n": n, "m": m, "o": o, "d": 4},
            "R2_d2_nullity": null_r2,
            "R2_recovers": (null_r2 == 1),
            "R4_b2_cols": M_f2.shape[1],
            "R4_b2_rank": rk_f2,
            "R4_b2_nullity": M_f2.shape[1] - rk_f2,
            "R4_b2_exact_match": Fm.subspace_equal(O_f2, uov_m.O_basis),
            "R4_b2_verify": uov_m.verify(O_f2)[0],
            "R4_full_cols": M_r4.shape[1],
            "R4_full_rank": rk_r4,
            "R4_full_nullity": M_r4.shape[1] - rk_r4,
            "R4_full_exact_match": Fm.subspace_equal(O_r4, uov_m.O_basis),
            "col_reduction_pct": round(100.0 * (1.0 - M_f2.shape[1] / M_r4.shape[1]), 2),
        })
    out["frobenius_filtered_R4_b2_vs_R4"] = frob_comp

    # 3. Odd-characteristic UOV in R^{(3)} (Furue-Ikematsu 2026/298 verification)
    uov3 = generate_uov(q=3, n=5, m=4, o=2, seed=55)
    F3 = uov3.field
    th3 = theoretical_truncated_hilbert_series(5, 4, 2, p=3, ell=1, max_deg=4)
    M3_odd, cols3_odd = build_truncated_macaulay_matrix(F3, 5, 4, uov3.P_mats, max_exp=3)
    rk3_odd = F3.rank(M3_odd)
    K3_odd = F3.nullspace(M3_odd)
    O3_odd = extract_oil_subspace_from_truncated_kernel(F3, 5, 4, K3_odd, cols3_odd, max_exp=3)
    out["uov_odd_char_R3"] = {
        "params": {"q": 3, "n": 5, "m": 4, "o": 2, "d": 4},
        "matrix_shape": list(M3_odd.shape),
        "observed_rank": rk3_odd,
        "observed_nullity": M3_odd.shape[1] - rk3_odd,
        "predicted_nullity": th3[4]["predicted_nullity"],
        "exact_subspace_match": F3.subspace_equal(O3_odd, uov3.O_basis),
        "verify_ok": uov3.verify(O3_odd)[0],
    }

    # 4. Exact Syzygy Discoveries Verification:
    # (a) Eagon-Northcott UOV degree-(v+2) syzygy in R^{(4)}
    uov_en = generate_uov(q=256, n=6, m=4, o=3, seed=0)
    F256 = uov_en.field
    M_en_uov, _ = build_truncated_macaulay_matrix(F256, 6, 5, uov_en.P_mats, max_exp=4)
    rng = np.random.default_rng(500)
    P_gen = [np.triu(F256.random_array((6, 6), rng)) for _ in range(4)]
    M_en_gen, _ = build_truncated_macaulay_matrix(F256, 6, 5, P_gen, max_exp=4)
    # (b) Frobenius-boundary syzygy x_j^2 * P_i^2 == 0 in R^{(4, 3)} at d=6 (m*n = 10 extra syzygies)
    F16 = GF(16)
    rng16 = np.random.default_rng(77)
    P_g5 = [np.triu(F16.random_array((5, 5), rng16)) for _ in range(2)]
    M_b3, _ = build_truncated_macaulay_matrix(F16, 5, 6, P_g5, max_exp=4, frob_weight_bound=3)
    rk_b3 = F16.rank(M_b3)
    out["syzygy_discoveries"] = {
        "eagon_northcott_deg_v_plus_2": {
            "params": {"q": 256, "n": 6, "m": 4, "o": 3, "v": 3, "d": 5},
            "uov_rank": F256.rank(M_en_uov),
            "generic_rank": F256.rank(M_en_gen),
            "extra_syzygies_observed": F256.rank(M_en_gen) - F256.rank(M_en_uov),
            "predicted_C_m_v_plus_1": 1,
        },
        "frobenius_boundary_R4_b3_deg6": {
            "params": {"q": 16, "n": 5, "m": 2, "b": 3, "d": 6},
            "matrix_shape": list(M_b3.shape),
            "observed_rank": rk_b3,
            "observed_nullity": M_b3.shape[1] - rk_b3,
            "naive_no_boundary_nullity": 10,
            "extra_boundary_syzygies_mn": 10,
            "exact_match": (M_b3.shape[1] - rk_b3 == 20),
        },
    }

    # 5. SNOVA Live End-to-End Key Recovery across ALL 3 Regimes:
    #   (a) Non-symmetric Odd-Char SNOVA (q=5, v=3, o=2, m=2, l=2, sym=False)
    #   (b) Hardened Symmetric Odd-Char SNOVA l=2 (q=5, v=2, o=3, m=3, l=2, sym=True, diag_2forms==0!)
    #   (c) Hardened Symmetric Odd-Char SNOVA l=3 (q=3, v=2, o=2, m=2, l=3, sym=True, diag_2forms==0!)
    #   (d) Char-2 vs Odd-Char Bipartite Nilpotency Comparison at md=(2, 2)
    snova_logs = {}
    for key, cfg in [
        ("odd_nonsym_l2", {"q": 5, "v": 3, "o": 2, "m": 2, "l": 2, "sym": False, "md": (2, 2), "seed": 19}),
        ("odd_sym_l2_unbalanced", {"q": 5, "v": 2, "o": 3, "m": 3, "l": 2, "sym": True, "md": (3, 2), "seed": 42}),
        ("odd_sym_l3_unbalanced", {"q": 3, "v": 2, "o": 2, "m": 2, "l": 3, "sym": True, "md": (2, 2, 1), "seed": 77}),
    ]:
        s = generate_snova(
            q=cfg["q"], v=cfg["v"], o=cfg["o"], l=cfg["l"], m=cfg["m"],
            symmetric_F=cfg["sym"], seed=cfg["seed"],
        )
        ext = s.ext_field
        M, cols, meta = build_snova_multieigenspace_wedge_matrix(s, cfg["md"], use_diagonal_skew=True)
        rk = ext.rank(M)
        null = M.shape[1] - rk
        K = ext.nullspace(M)
        O0_rec, O_base_rec = extract_snova_oil_from_multieigenspace_kernel(
            s, cfg["md"], K, cols, meta["decomp"], slot=0
        )
        ok, msg = s.verify(O_base_rec)
        exact = s.field.subspace_equal(O_base_rec, s.O_basis)
        n_vec = tuple(cfg["v"] + cfg["o"] for _ in range(cfg["l"]))
        o_vec = tuple(cfg["o"] for _ in range(cfg["l"]))
        th_s = exact_multieigenspace_snova_series_coeff(
            n_vec=n_vec, o_vec=o_vec, m=cfg["m"], p=s.field.char,
            multideg=cfg["md"], symmetric_F=cfg["sym"],
        )
        snova_logs[key] = {
            "params": cfg,
            "gen_counts": meta["gen_counts"],
            "matrix_shape": list(M.shape),
            "observed_rank": rk,
            "observed_nullity": null,
            "oil_kernel_dim": meta["expected_oil_kernel_dim"],
            "hilbert_raw_coeff": th_s["raw_series_coeff"],
            "exact_base_field_oil_match": exact,
            "verify_ok": ok,
            "verify_msg": msg,
        }

    # Char-2 vs Odd-Char Bipartite Nilpotency comparison at md=(2, 2)
    nilp_cmp = {}
    for tag, q, inc_min in [("GF4_no_minors", 4, ()), ("GF4_with_2x2_minors", 4, (2,)), ("GF5_odd_no_minors", 5, ())]:
        s = generate_snova(q=q, v=3, o=2, l=2, m=3, symmetric_F=True, seed=23)
        M, _, _ = build_snova_multieigenspace_wedge_matrix(
            s, (2, 2), use_diagonal_skew=False, include_bipartite_minors=inc_min
        )
        rk = s.ext_field.rank(M)
        th = theoretical_bipartite_snova_hilbert_series(
            n=5, m_bipartite=3, o=2, p=s.field.char, max_d0=2, max_d1=2,
            include_diag_m=0, include_char2_minors=(2 in inc_min),
        )
        nilp_cmp[tag] = {
            "shape": list(M.shape),
            "observed_rank": rk,
            "observed_nullity": M.shape[1] - rk,
            "predicted_nullity": th[(2, 2)]["predicted_nullity"],
            "exact_match": (M.shape[1] - rk == th[(2, 2)]["predicted_nullity"]),
        }
    snova_logs["char2_vs_odd_nilpotency_check"] = nilp_cmp

    # Live End-to-End Unbalanced Projection (a_0=1, a_1=2) + Galois-Conjugate Linear-Polarization Lifting!
    s_proj = generate_snova(q=5, v=2, o=3, l=2, m=3, symmetric_F=False, seed=37)
    # Drop 1 coord from E_0 (n_0=4, o_0'=2) and 2 coords from E_1 (n_1=3, o_1'=1), solve at md=(2, 1)!
    proj_coords = {0: [0, 1, 2, 3], 1: [0, 1, 2]}
    Mp, colsp, metap = build_snova_multieigenspace_wedge_matrix(
        s_proj, (2, 1), use_diagonal_skew=True, project_coords=proj_coords
    )
    rkp = s_proj.ext_field.rank(Mp)
    Kp = s_proj.ext_field.nullspace(Mp)
    O0_lifted, O_base_lifted = extract_snova_oil_from_multieigenspace_kernel(
        s_proj, (2, 1), Kp, colsp, metap["decomp"], slot=0, coord_sets=metap["coord_sets"]
    )
    ok_p, msg_p = s_proj.verify(O_base_lifted)
    snova_logs["unbalanced_projection_and_polarization_lift"] = {
        "params": {"q": 5, "v": 2, "o": 3, "m": 3, "l": 2, "sym": False, "md": [2, 1], "a_proj": [1, 2]},
        "matrix_shape": list(Mp.shape),
        "observed_rank": rkp,
        "observed_nullity": Mp.shape[1] - rkp,
        "expected_oil_kernel_dim": metap["expected_oil_kernel_dim"],
        "lifted_O0_dim": int(O0_lifted.shape[0]),
        "exact_full_base_oil_match": s_proj.field.subspace_equal(O_base_lifted, s_proj.O_basis),
        "verify_ok": ok_p,
        "verify_msg": msg_p,
    }
    out["snova_live_verifications"] = snova_logs

    # 6. Support Minors + Rectangular MinRank live verification (odd char & char 2)
    uov_sm_odd = generate_uov(q=5, n=5, m=10, o=2, seed=42)
    sm_odd = solve_toy_uov_via_support_minors(uov_sm_odd.field, uov_sm_odd.B_mats, o=2, b=2)
    uov_sm_c2 = generate_uov(q=16, n=5, m=10, o=2, seed=42)
    sm_c2 = solve_toy_uov_via_support_minors(uov_sm_c2.field, uov_sm_c2.B_mats, o=2, b=2)
    uov_rect = generate_uov(q=16, n=8, m=3, o=3, seed=10)
    rect_drop = verify_rectangular_minrank_drop(uov_rect.field, uov_rect.B_mats, uov_rect.O_basis, k=3, seed=1)
    out["minrank_support_minors"] = {
        "rectangular_rank_drop": rect_drop,
        "support_minors_odd_char": {
            "meta": sm_odd["meta"],
            "rank": sm_odd["rank"],
            "nullity": sm_odd["nullity"],
            "deg0_plucker_rank": sm_odd.get("deg0_plucker_rank"),
            "recovered": sm_odd["recovered"],
            "exact_match": uov_sm_odd.field.subspace_equal(sm_odd["O_recovered"], uov_sm_odd.O_basis),
            "verify_ok": uov_sm_odd.verify(sm_odd["O_recovered"])[0],
        },
        "support_minors_char2": {
            "meta": sm_c2["meta"],
            "rank": sm_c2["rank"],
            "nullity": sm_c2["nullity"],
            "deg0_plucker_rank": sm_c2.get("deg0_plucker_rank"),
            "recovered": sm_c2["recovered"],
            "exact_match": uov_sm_c2.field.subspace_equal(sm_c2["O_recovered"], uov_sm_c2.O_basis),
            "verify_ok": uov_sm_c2.verify(sm_c2["O_recovered"])[0],
        },
    }

    # 7. MAYO Whipped Map Polar Cancellation & Key-Recovery Sufficiency Verification
    mayo = generate_mayo(q=16, n=8, m=6, o=2, k=3, seed=5)
    out["mayo_whipping_audit"] = analyze_whipped_polar_cancellation(mayo, seed=7)
    return out


def run_nist_parameter_margin_benchmarks() -> Dict[str, Any]:
    results: Dict[str, Any] = {"uov": [], "mayo": [], "snova": []}

    # 1. NIST UOV
    for p in NIST_UOV_PARAMS:
        row: Dict[str, Any] = dict(p)
        row["target_bits"] = {1: 143, 3: 207, 5: 272}[p["level"]]
        row["attacks"] = {}
        for mode in ["wedge_R2", "div_wedge_2", "frob_R4_b2", "trunc_R4"]:
            row["attacks"][mode] = eval_uov_truncated_attack(
                p["n"], p["m"], p["o"], p["q"], mode=mode, max_deg=34
            )
        row["attacks"]["rect_minrank_sm"] = eval_rectangular_minrank_uov(
            p["n"], p["m"], p["o"], p["q"], max_k=3, max_b=25
        )
        results["uov"].append(row)

    # 2. NIST MAYO (Round 2 & Round 3)
    for p in NIST_MAYO_PARAMS:
        row = dict(p)
        row["target_bits"] = {1: 143, 3: 207, 5: 272}[p["level"]]
        row["attacks"] = {}
        for mode in ["wedge_R2", "div_wedge_2", "frob_R4_b2", "trunc_R4", "trunc_R8"]:
            row["attacks"][mode] = eval_uov_truncated_attack(
                p["n"], p["m"], p["o"], p["q"], mode=mode, max_deg=44
            )
        row["attacks"]["rect_minrank_sm"] = eval_rectangular_minrank_uov(
            p["n"], p["m"], p["o"], p["q"], max_k=3, max_b=25
        )
        results["mayo"].append(row)

    # 3. NIST SNOVA (All 11 Official Round 2 char-2 sets + odd-char q=19 counterparts)
    for p in NIST_SNOVA_PARAMS:
        row = dict(p)
        row["attacks"] = {}
        if p["q"] == 16:
            row["attacks"]["char2_nonsym_plain"] = eval_snova_multieigenspace_attack(
                p["v"], p["o"], p["q"], p["l"], symmetric_F=False, include_char2_minors=False
            )
            row["attacks"]["char2_nonsym_div2"] = eval_snova_multieigenspace_attack(
                p["v"], p["o"], p["q"], p["l"], symmetric_F=False, include_char2_minors=True
            )
            row["attacks"]["char2_sym_plain"] = eval_snova_multieigenspace_attack(
                p["v"], p["o"], p["q"], p["l"], symmetric_F=True, include_char2_minors=False
            )
            row["attacks"]["char2_sym_div2"] = eval_snova_multieigenspace_attack(
                p["v"], p["o"], p["q"], p["l"], symmetric_F=True, include_char2_minors=True
            )
        else:
            row["attacks"]["odd_nonsym"] = eval_snova_multieigenspace_attack(
                p["v"], p["o"], p["q"], p["l"], symmetric_F=False, include_char2_minors=False
            )
            row["attacks"]["odd_sym_hardened"] = eval_snova_multieigenspace_attack(
                p["v"], p["o"], p["q"], p["l"], symmetric_F=True, include_char2_minors=False
            )
        results["snova"].append(row)

    return results


def main() -> None:
    print("Running live finite-field verifications...")
    live = run_live_toy_verifications()
    print("Running full NIST Round 2 & Round 3 complexity benchmarks...")
    nist = run_nist_parameter_margin_benchmarks()

    payload = {
        "live_verifications": _to_jsonable(live),
        "nist_parameter_margins": _to_jsonable(nist),
    }

    out_path = Path("results/multivariate_cryptanalysis_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved results to {out_path}")

    # Print crisp summary of SNOVA exact weighted row-weight comparison (char2+div2 vs odd_nonsym!)
    print("\n=== SNOVA EXACT WEIGHTED ROW-WEIGHT COMPARISON (char2 plain vs char2+div2 vs odd nonsym vs odd sym) ===")
    snova_by_key = {(r["v"], r["o"], r["l"], r["q"]): r for r in nist["snova"]}
    for r in nist["snova"]:
        if r["q"] != 16:
            continue
        v, o, l, tgt = r["v"], r["o"], r["l"], r["target"]
        r_odd = snova_by_key.get((v, o, l, 19))

        def f(d):
            if d is None:
                return "UNSOLVABLE"
            fl = "*" if d["log2_gates_wiedemann"] < tgt else " "
            return f"2^{d['log2_gates_wiedemann']:5.1f}{fl} {d['multideg']}"

        c2_p = f(r["attacks"]["char2_nonsym_plain"])
        c2_d = f(r["attacks"]["char2_nonsym_div2"])
        o_ns = f(r_odd["attacks"]["odd_nonsym"]) if r_odd else "N/A"
        o_sy = f(r_odd["attacks"]["odd_sym_hardened"]) if r_odd else "N/A"
        print(f"{r['name']:24s} ({tgt:3d}b) | c2_plain={c2_p:22s} | c2+div2={c2_d:22s} | odd_ns={o_ns:22s} | odd_sym={o_sy}")


if __name__ == "__main__":
    main()
