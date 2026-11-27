"""Held-out benchmark campaign for Automated Unravelling & Symbolic Congruence Discovery."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

from research.factoring.congruence_discover import discover_all_frontiers
from research.factoring.math_utils import verify_factorization
from research.factoring.mv_frontiers import (
    common_prime_mixed_gm_lp_bound,
    common_prime_wiener_factor,
    generate_common_prime_rsa,
    generate_multipower_rsa,
    multipower_mixed_lp_bound,
    multipower_wiener_factor,
)
from research.factoring.unravel_solvers import (
    common_prime_homog_eg_asymptotic,
    common_prime_homog_eg_factor,
    common_prime_homog_eg_lp_bound,
    crt_rsa_3level_filtration_lp_bound,
    crt_rsa_bm_linear_bound,
    crt_rsa_g2_pure_modular_bound,
    crt_rsa_jm07_bound,
    generate_crt_rsa_full_e,
    generate_small_prime_diff_rsa,
    multipower_mixed_ep_asymptotic_r2,
    multipower_mixed_ep_factor,
    multipower_mixed_ep_lp_bound,
    spd_de_weger_wiener_factor,
    spd_fermat_baseline,
    spd_unravelled_asymptotic,
    spd_unravelled_factor,
    spd_unravelled_lp_bound,
    standard_rsa_unravelling_audit,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_unravel_discover.json"
HELD_OUT_SEEDS = (6001, 6002, 6003, 6004, 6005)


def _med(vals: list[float]) -> float:
    return float(statistics.median(vals)) if vals else 0.0


def run_exp1_symbolic_discovery() -> dict[str, Any]:
    print("=== Exp 1: Automated Symbolic Congruence Discovery (5 RSA Families) ===", flush=True)
    families = discover_all_frontiers()
    all_ver = all(f["all_congruences_verified"] for f in families)
    for fam in families:
        top = fam["unravellings_ranked"][0] if fam["unravellings_ranked"] else {}
        print(
            f"  [{fam['family']}] factors={len(fam['public_factors_discovered'])}, "
            f"congruences={len(fam['congruences_harvested'])}, verified={fam['all_congruences_verified']}, "
            f"top={top.get('name')} (LP delta={fam['top_lp_delta_max']:.4f})",
            flush=True,
        )
    return {
        "families": families,
        "n_families": len(families),
        "all_verified": all_ver,
    }


def run_exp2_multipower_dual_modulus() -> dict[str, Any]:
    print("\n=== Exp 2: Multi-Power RSA Mixed-(e, p) Dual-Public-Modulus Discovery ===", flush=True)
    asym = multipower_mixed_ep_asymptotic_r2()
    may_asym = 2.0 / 9.0

    convergence_r2: list[dict[str, Any]] = []
    for te in (4, 6, 8, 9, 10, 12, 16, 20, 30, 40):
        lo_tp = max(1, round(0.32 * te) - 1)
        hi_tp = min(te, round(0.55 * te) + 1)
        tp_cands = sorted(set(range(lo_tp, hi_tp + 1)) | ({2} if te <= 10 else set()))
        best_k = None
        for tp in tp_cands:
            cand = multipower_mixed_ep_lp_bound(r=2, te=te, tp=tp, extra_k=0, orientation="k_leading")
            if best_k is None or cand["delta_max"] > best_k["delta_max"]:
                best_k = cand
        assert best_k is not None
        best_tp = best_k["tp"]

        u_lead_delta = None
        if te <= 12:
            u_lead_delta = multipower_mixed_ep_lp_bound(
                r=2, te=te, tp=best_tp, extra_k=0, orientation="u_leading"
            )["delta_max"]

        tp_pq = min(te, 30)
        best_pq = max(
            (multipower_mixed_lp_bound(2, tp_pq, tq)["delta_max"] for tq in range(max(0, round(0.28 * tp_pq)), round(0.45 * tp_pq) + 2)),
            default=0.0,
        )
        row = {
            "te": te,
            "best_tp": best_tp,
            "tp_over_te": best_tp / te,
            "k_lead_delta": best_k["delta_max"],
            "k_lead_dim": best_k["dim"],
            "u_lead_delta": u_lead_delta,
            "mixed_pq_delta": best_pq,
            "may_1var_asymptotic": may_asym,
            "closed_form_asymptotic": asym,
        }
        convergence_r2.append(row)
        print(
            f"  [conv te={te:2d}, tp={best_tp:2d}] k-lead={row['k_lead_delta']:.4f} (dim={row['k_lead_dim']:3d}) "
            f"vs May={may_asym:.4f}, asym={asym:.4f}",
            flush=True,
        )

    orientation_comparison: list[dict[str, Any]] = []
    for te, tp in ((4, 2), (6, 2), (8, 4), (9, 4), (10, 4), (12, 4)):
        k_lp = multipower_mixed_ep_lp_bound(2, te, tp, extra_k=0, orientation="k_leading")
        u_lp = multipower_mixed_ep_lp_bound(2, te, tp, extra_k=0, orientation="u_leading")
        rec = {
            "te": te,
            "tp": tp,
            "dim": k_lp["dim"],
            "k_lead_delta": k_lp["delta_max"],
            "u_lead_delta": u_lp["delta_max"],
            "phase_gap": k_lp["delta_max"] - u_lp["delta_max"],
        }
        orientation_comparison.append(rec)
        print(
            f"  [orient te={te:2d}, tp={tp}] k-lead={rec['k_lead_delta']:.4f} vs u-lead={rec['u_lead_delta']:.4f} "
            f"(gap=+{rec['phase_gap']:.4f})",
            flush=True,
        )

    live_configs = [
        {"label": "mp_ep_512_d215", "bits": 512, "r": 2, "delta": 0.215, "te": 6, "tp": 2, "prec_bits": None},
        {"label": "mp_ep_256_d223", "bits": 256, "r": 2, "delta": 0.223, "te": 9, "tp": 4, "prec_bits": 768},
    ]
    live_heldout: list[dict[str, Any]] = []
    for cfg in live_configs:
        lp_info = multipower_mixed_ep_lp_bound(cfg["r"], cfg["te"], cfg["tp"], orientation="k_leading")
        wiener_ok = 0
        solved_ok = 0
        all_ver = True
        dims: list[int] = []
        lll_times: list[float] = []
        res_times: list[float] = []
        tot_times: list[float] = []

        for seed in HELD_OUT_SEEDS:
            inst = generate_multipower_rsa(bits=cfg["bits"], r=cfg["r"], delta=cfg["delta"], seed=seed)
            n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
            exp_fac = {p: cfg["r"], q: 1}

            w_res = multipower_wiener_factor(n, e, r=cfg["r"])
            if w_res["solved"] and w_res["factors"] == exp_fac and verify_factorization(n, w_res["factors"]):
                wiener_ok += 1

            res = multipower_mixed_ep_factor(
                n,
                e,
                delta_target=cfg["delta"],
                r=cfg["r"],
                te=cfg["te"],
                tp=cfg["tp"],
                prec_bits=cfg["prec_bits"],
            )
            dims.append(res["dim"])
            lll_times.append(res["lll_ms"])
            res_times.append(res["res_ms"])
            tot_times.append(res["elapsed_ms"])
            if res["solved"] and res["factors"] == exp_fac and verify_factorization(n, res["factors"]):
                solved_ok += 1
            else:
                all_ver = False

        rec = {
            **cfg,
            "n_seeds": len(HELD_OUT_SEEDS),
            "wiener_solved": wiener_ok,
            "may_1var_asymptotic": may_asym,
            "solved": solved_ok,
            "all_verified": all_ver and solved_ok == len(HELD_OUT_SEEDS),
            "dim": dims[0] if dims else lp_info["dim"],
            "lp_delta_max": lp_info["delta_max"],
            "median_lll_ms": _med(lll_times),
            "median_res_ms": _med(res_times),
            "median_total_ms": _med(tot_times),
        }
        live_heldout.append(rec)
        print(
            f"  [Live {cfg['label']}] Wiener={wiener_ok}/5, Mixed-(e,p)={solved_ok}/5 "
            f"(verified={rec['all_verified']}, dim={rec['dim']}, LLL={rec['median_lll_ms']:.0f}ms, Res={rec['median_res_ms']:.1f}ms)",
            flush=True,
        )

    return {
        "closed_form_asymptotic": asym,
        "may_1var_asymptotic": may_asym,
        "convergence_r2": convergence_r2,
        "orientation_comparison": orientation_comparison,
        "live_heldout": live_heldout,
    }


def run_exp3_common_prime_full_closure() -> dict[str, Any]:
    print("\n=== Exp 3: Common-Prime RSA 1D Homog-(e, G) Full-Spectrum Closure ===", flush=True)
    gamma_sweep: list[dict[str, Any]] = []
    for gamma in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        wiener = max(0.0, 0.25 - 0.5 * gamma)
        modg_1var = gamma * gamma
        homog_asym = common_prime_homog_eg_asymptotic(gamma)

        best_h = max(
            (common_prime_homog_eg_lp_bound(gamma, te=16, tg=tg) for tg in range(1, max(2, round(16 * gamma) + 3))),
            key=lambda x: x["delta_max"],
        )
        best_gm = max(
            (common_prime_mixed_gm_lp_bound(gamma, tg, 24 - tg) for tg in range(2, 22)),
            key=lambda x: x["delta_max"],
        )
        unified = max(homog_asym, best_gm["delta_max"])
        classical = max(wiener, modg_1var)
        row = {
            "gamma": gamma,
            "wiener_asymptotic": wiener,
            "modg_1var_asymptotic": modg_1var,
            "homog_eg_asymptotic": homog_asym,
            "homog_eg_lp_delta": best_h["delta_max"],
            "homog_eg_best_tg": best_h["tg"],
            "homog_eg_dim": best_h["dim"],
            "mixed_gm_delta": best_gm["delta_max"],
            "mixed_gm_best_tg": best_gm["tg"],
            "mixed_gm_best_tm": best_gm["tm"],
            "mixed_gm_dim": best_gm["dim"],
            "unified_envelope": unified,
            "classical_best": classical,
            "gain_over_classical": unified - classical,
        }
        gamma_sweep.append(row)
        print(
            f"  [gamma={gamma:.2f}] Classical={classical:.4f}, Homog-(e,G)={homog_asym:.4f} "
            f"(LP16={row['homog_eg_lp_delta']:.4f}), Mixed-(G,M)={row['mixed_gm_delta']:.4f}, "
            f"Unified={unified:.4f} (+{row['gain_over_classical']:.4f})",
            flush=True,
        )

    live_configs = [
        {"label": "cp_eg_512_g15_d178", "bits": 512, "gamma": 0.15, "delta": 0.178, "te": 12, "tg": 2},
        {"label": "cp_eg_512_g20_d158", "bits": 512, "gamma": 0.20, "delta": 0.158, "te": 10, "tg": 2},
        {"label": "cp_eg_512_g25_d140", "bits": 512, "gamma": 0.25, "delta": 0.140, "te": 8, "tg": 2},
    ]
    live_heldout: list[dict[str, Any]] = []
    for cfg in live_configs:
        wiener_ok = 0
        solved_ok = 0
        all_ver = True
        dims: list[int] = []
        lll_times: list[float] = []
        gcd_times: list[float] = []
        tot_times: list[float] = []

        for seed in HELD_OUT_SEEDS:
            inst = generate_common_prime_rsa(bits=cfg["bits"], gamma=cfg["gamma"], delta=cfg["delta"], seed=seed)
            n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
            exp_fac = {p: 1, q: 1}

            w_res = common_prime_wiener_factor(n, e)
            if w_res["solved"] and w_res["factors"] == exp_fac and verify_factorization(n, w_res["factors"]):
                wiener_ok += 1

            res = common_prime_homog_eg_factor(
                n, e, gamma=cfg["gamma"], delta_target=cfg["delta"], te=cfg["te"], tg=cfg["tg"]
            )
            dims.append(res["dim"])
            lll_times.append(res["lll_ms"])
            gcd_times.append(res["gcd_ms"])
            tot_times.append(res["elapsed_ms"])
            if res["solved"] and res["factors"] == exp_fac and verify_factorization(n, res["factors"]):
                solved_ok += 1
            else:
                all_ver = False

        rec = {
            **cfg,
            "wiener_asymptotic": max(0.0, 0.25 - 0.5 * cfg["gamma"]),
            "homog_eg_asymptotic": common_prime_homog_eg_asymptotic(cfg["gamma"]),
            "n_seeds": len(HELD_OUT_SEEDS),
            "wiener_solved": wiener_ok,
            "solved": solved_ok,
            "all_verified": all_ver and solved_ok == len(HELD_OUT_SEEDS),
            "dim": dims[0] if dims else cfg["te"] + 1,
            "median_lll_ms": _med(lll_times),
            "median_gcd_ms": _med(gcd_times),
            "median_total_ms": _med(tot_times),
        }
        live_heldout.append(rec)
        print(
            f"  [Live {cfg['label']}] Wiener={wiener_ok}/5, Homog-(e,G)={solved_ok}/5 "
            f"(verified={rec['all_verified']}, dim={rec['dim']}, LLL={rec['median_lll_ms']:.0f}ms, GCD={rec['median_gcd_ms']:.1f}ms)",
            flush=True,
        )

    return {
        "gamma_sweep": gamma_sweep,
        "live_heldout": live_heldout,
    }


def run_exp4_crt_spd_and_barrier() -> dict[str, Any]:
    print("\n=== Exp 4: CRT-RSA Full-e Filtration, SPD Unravelling & Standard RSA Barrier ===", flush=True)
    # 4A: CRT-RSA alpha=1.0 filtration & curves
    jm07_curve: list[dict[str, Any]] = []
    for m in (3, 5, 10, 20, 50, 100, 150):
        lo_t = max(0, round(0.25 * m) - 2)
        hi_t = round(0.42 * m) + 2
        best = max((crt_rsa_jm07_bound(m, t_dp, alpha=1.0) for t_dp in range(lo_t, hi_t + 1)), key=lambda r: r["delta_max"])
        jm07_curve.append(best)

    g2_pure_curve: list[dict[str, Any]] = [
        crt_rsa_g2_pure_modular_bound(m, 2 * m, alpha=1.0) for m in (10, 20, 40, 60)
    ]

    filtration_3level_comparisons: list[dict[str, Any]] = []
    jm3_ref = crt_rsa_jm07_bound(3, 3, alpha=1.0)
    for te, tr, mc, mac in ((6, 0, 3, 6), (6, 2, 3, 6), (6, 3, 3, 6)):
        r_on = crt_rsa_3level_filtration_lp_bound(te, tr, mc, mac, alpha=1.0, use_g12=True)
        r_off = crt_rsa_3level_filtration_lp_bound(te, tr, mc, mac, alpha=1.0, use_g12=False)
        comp = {
            "te": te,
            "tr": tr,
            "max_c": mc,
            "max_ac": mac,
            "delta_with_g12": r_on["delta_max"],
            "dim_with_g12": r_on["dim"],
            "delta_without_g12": r_off["delta_max"],
            "dim_without_g12": r_off["dim"],
            "jm07_m3_delta": jm3_ref["delta_max"],
            "gain_over_no_g12": r_on["delta_max"] - r_off["delta_max"],
        }
        filtration_3level_comparisons.append(comp)
        print(
            f"  [CRT te={te}, tr={tr}] 3-level={comp['delta_with_g12']:.5f} vs no-g12={comp['delta_without_g12']:.5f} "
            f"(JM07 m=3: {jm3_ref['delta_max']:.5f})",
            flush=True,
        )

    crt_full_e_sweep = {
        "alpha": 1.0,
        "bm_linear": crt_rsa_bm_linear_bound(1.0),
        "jm07_curve": jm07_curve,
        "g2_pure_modular_curve": g2_pure_curve,
        "filtration_3level_comparisons": filtration_3level_comparisons,
    }

    # 4B: Full-e CRT-RSA keygen & algebraic identity audit
    kg_times: list[float] = []
    alphas: list[float] = []
    id_ok = 0
    for seed in HELD_OUT_SEEDS:
        t0 = time.perf_counter()
        inst = generate_crt_rsa_full_e(bits=512, delta=0.07, seed=seed)
        kg_times.append((time.perf_counter() - t0) * 1000.0)
        alphas.append(inst["alpha_actual"])
        n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
        dp, dq, k, l = inst["dp"], inst["dq"], inst["k"], inst["l"]
        s = p + q - 1
        z = k * l
        g1 = 1 - n * z + z * s
        g2 = -e * (dp + dq) + g1
        f_tlp = e * e * dp * dq + g2
        if f_tlp == 0 and g1 % e == 0 and g2 % (e * e) == 0 and (e * dp) % (p - 1) == 1 and (e * dq) % (q - 1) == 1:
            id_ok += 1

    crt_full_e_keygen_audit = {
        "n_seeds": len(HELD_OUT_SEEDS),
        "bits": 512,
        "delta_target": 0.07,
        "median_keygen_ms": _med(kg_times),
        "min_alpha_actual": min(alphas),
        "identities_verified": id_ok,
    }
    print(
        f"  [CRT full-e audit] keygen={crt_full_e_keygen_audit['median_keygen_ms']:.2f}ms, "
        f"min_alpha={crt_full_e_keygen_audit['min_alpha_actual']:.4f}, verified={id_ok}/5",
        flush=True,
    )

    # 4C: SPD gamma sweep & live 512-bit held-out factoring
    bd_std = 1.0 - 1.0 / math.sqrt(2.0)
    spd_gamma_sweep: list[dict[str, Any]] = []
    for gamma in (0.28, 0.32, 0.35, 0.38, 0.40, 0.43, 0.46, 0.50):
        lp = spd_unravelled_lp_bound(gamma, m=6)
        row = {
            "gamma": gamma,
            "de_weger_wiener": lp["de_weger_wiener"],
            "spd_lp_m6": lp["delta_max"],
            "spd_lp_dim": lp["dim"],
            "spd_asymptotic": lp["asymptotic_formula"],
            "bd_standard": bd_std,
        }
        spd_gamma_sweep.append(row)

    spd_live_configs = [
        {"label": "spd_512_g40_d400", "bits": 512, "gamma": 0.40, "delta": 0.40, "m": 4},
        {"label": "spd_512_g35_d500", "bits": 512, "gamma": 0.35, "delta": 0.50, "m": 4},
    ]
    spd_live_heldout: list[dict[str, Any]] = []
    for cfg in spd_live_configs:
        fermat_ok = 0
        dw_wiener_ok = 0
        solved_ok = 0
        all_ver = True
        dims: list[int] = []
        lll_times: list[float] = []
        res_times: list[float] = []
        tot_times: list[float] = []

        for seed in HELD_OUT_SEEDS:
            inst = generate_small_prime_diff_rsa(bits=cfg["bits"], gamma=cfg["gamma"], delta=cfg["delta"], seed=seed)
            n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
            exp_fac = {p: 1, q: 1}

            f_res = spd_fermat_baseline(n)
            if f_res["solved"] and f_res["factors"] == exp_fac and verify_factorization(n, f_res["factors"]):
                fermat_ok += 1

            dw_res = spd_de_weger_wiener_factor(n, e)
            if dw_res["solved"] and dw_res["factors"] == exp_fac and verify_factorization(n, dw_res["factors"]):
                dw_wiener_ok += 1

            res = spd_unravelled_factor(n, e, gamma=cfg["gamma"], delta_target=cfg["delta"], m=cfg["m"])
            dims.append(res["dim"])
            lll_times.append(res["lll_ms"])
            res_times.append(res["res_ms"])
            tot_times.append(res["elapsed_ms"])
            if res["solved"] and res["factors"] == exp_fac and verify_factorization(n, res["factors"]):
                solved_ok += 1
            else:
                all_ver = False

        rec = {
            **cfg,
            "de_weger_wiener_asymptotic": max(0.0, 0.75 - cfg["gamma"]),
            "spd_asymptotic": spd_unravelled_asymptotic(cfg["gamma"]),
            "n_seeds": len(HELD_OUT_SEEDS),
            "fermat_solved": fermat_ok,
            "de_weger_wiener_solved": dw_wiener_ok,
            "solved": solved_ok,
            "all_verified": all_ver and solved_ok == len(HELD_OUT_SEEDS),
            "dim": dims[0] if dims else 0,
            "median_lll_ms": _med(lll_times),
            "median_res_ms": _med(res_times),
            "median_total_ms": _med(tot_times),
        }
        spd_live_heldout.append(rec)
        print(
            f"  [Live {cfg['label']}] Fermat={fermat_ok}/5, dW-Wiener={dw_wiener_ok}/5, Unravel={solved_ok}/5 "
            f"(verified={rec['all_verified']}, dim={rec['dim']}, LLL={rec['median_lll_ms']:.0f}ms, Res={rec['median_res_ms']:.1f}ms)",
            flush=True,
        )

    # 4D: Standard RSA Barrier Audit
    standard_rsa_barrier_audit = {
        "m6": standard_rsa_unravelling_audit(m=6),
        "m10": standard_rsa_unravelling_audit(m=10),
    }

    return {
        "crt_full_e_sweep": crt_full_e_sweep,
        "crt_full_e_keygen_audit": crt_full_e_keygen_audit,
        "spd_gamma_sweep": spd_gamma_sweep,
        "spd_live_heldout": spd_live_heldout,
        "standard_rsa_barrier_audit": standard_rsa_barrier_audit,
    }


def _build_summary(results: dict[str, Any]) -> dict[str, Any]:
    e1 = results.get("exp1_symbolic_discovery", {})
    e2 = results.get("exp2_multipower_dual_modulus", {})
    e3 = results.get("exp3_common_prime_full_closure", {})
    e4 = results.get("exp4_crt_spd_and_barrier", {})

    all_live = (
        list(e2.get("live_heldout", []))
        + list(e3.get("live_heldout", []))
        + list(e4.get("spd_live_heldout", []))
    )
    total_solved = sum(r.get("solved", 0) for r in all_live)
    total_trials = sum(r.get("n_seeds", 0) for r in all_live)
    all_live_verified = bool(all_live) and all(r.get("all_verified", False) for r in all_live)

    mp_conv = e2.get("convergence_r2", [])
    cp_sweep = e3.get("gamma_sweep", [])
    crt_sweep = e4.get("crt_full_e_sweep", {})
    crt_3l = crt_sweep.get("filtration_3level_comparisons", [])
    tr0_row = next((r for r in crt_3l if r.get("tr") == 0), {})

    return {
        "n_families_discovered": e1.get("n_families", 0),
        "all_symbolic_congruences_verified": e1.get("all_verified", False),
        "n_live_configs": len(all_live),
        "live_solved_total": total_solved,
        "live_trials_total": total_trials,
        "all_live_verified": all_live_verified,
        "multipower_closed_form_r2": e2.get("closed_form_asymptotic", 0.0),
        "multipower_peak_lp_delta": mp_conv[-1]["k_lead_delta"] if mp_conv else 0.0,
        "common_prime_min_gain_over_classical": min((r["gain_over_classical"] for r in cp_sweep), default=0.0),
        "crt_tr0_pure_3level_delta": tr0_row.get("delta_with_g12", 0.0),
        "crt_jm07_m150_delta": crt_sweep.get("jm07_curve", [{}])[-1].get("delta_max", 0.0) if crt_sweep.get("jm07_curve") else 0.0,
        "crt_g2_pure_mod_m60_delta": crt_sweep.get("g2_pure_modular_curve", [{}])[-1].get("delta_max", 0.0) if crt_sweep.get("g2_pure_modular_curve") else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Automated Unravelling & Congruence Discovery Benchmarks")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of experiments to run (exp1,exp2,exp3,exp4).",
    )
    args = parser.parse_args()
    selected = (
        {s.strip().lower() for s in args.only.split(",") if s.strip()}
        if args.only
        else {"exp1", "exp2", "exp3", "exp4"}
    )
    valid = {"exp1", "exp2", "exp3", "exp4"}
    unknown = selected - valid
    if unknown:
        raise ValueError(f"Unknown --only experiment keys: {sorted(unknown)}")

    t_start = time.perf_counter()
    if args.only and RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text())
        results["meta"]["held_out_seeds"] = list(HELD_OUT_SEEDS)
        results["meta"]["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    else:
        results = {
            "meta": {
                "held_out_seeds": list(HELD_OUT_SEEDS),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        }

    if "exp1" in selected:
        results["exp1_symbolic_discovery"] = run_exp1_symbolic_discovery()
    if "exp2" in selected:
        results["exp2_multipower_dual_modulus"] = run_exp2_multipower_dual_modulus()
    if "exp3" in selected:
        results["exp3_common_prime_full_closure"] = run_exp3_common_prime_full_closure()
    if "exp4" in selected:
        results["exp4_crt_spd_and_barrier"] = run_exp4_crt_spd_and_barrier()

    results["summary"] = _build_summary(results)
    results["meta"]["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(
        f"\nSaved {RESULTS_PATH} in {results['meta']['total_elapsed_s']:.1f}s "
        f"(live {results['summary']['live_solved_total']}/{results['summary']['live_trials_total']}, "
        f"verified={results['summary']['all_live_verified']}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
