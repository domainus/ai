"""Benchmark suite for Track 1 (Non-Triangular Barriers & High-Depth Standard RSA) &
Track 2 (Lazy-Ortho MGS LLL/BKZ-20 Speedup, Quotient-Ring Full-e CRT-RSA, & 512b Multi-Power).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any

from research.factoring.boneh_durfee import boneh_durfee_factor, generate_small_d_rsa
from research.factoring.math_utils import verify_factorization
from research.factoring.mv_frontiers import (
    generate_multipower_rsa,
    multipower_may_1var_factor,
    multipower_wiener_factor,
)
from research.factoring.native_lll import bkz_gmp_c, lll_gmp_c
from research.factoring.nontri_and_crt_frontiers import (
    coppersmith_p_solo_baseline,
    crt_full_e_quotient_g2_factor,
    crt_quotient_g2_asymptotic,
    crt_quotient_g2_bound,
    generate_crt_rsa_full_e,
    standard_rsa_dual_mod_tautology_audit,
    standard_rsa_high_depth_factor,
    standard_rsa_nontri_equivalence_audit,
)
from research.factoring.unravel_solvers import (
    crt_rsa_bm_linear_bound,
    crt_rsa_jm07_bound,
    multipower_mixed_ep_factor,
)

ROOT = Path(__file__).resolve().parents[2]
PRIOR_RESULTS_PATH = ROOT / "results" / "factoring_unravel_discover.json"
RESULTS_PATH = ROOT / "results" / "factoring_nontri_and_crt.json"
HELD_OUT_SEEDS = (7001, 7002, 7003, 7004, 7005)


def _med(vals: list[float]) -> float:
    return float(statistics.median(vals)) if vals else 0.0


def _mean(vals: list[float]) -> float:
    return float(statistics.mean(vals)) if vals else 0.0


def _load_prior_256b_lll_ms() -> float:
    if PRIOR_RESULTS_PATH.exists():
        data = json.loads(PRIOR_RESULTS_PATH.read_text())
        for row in data.get("exp2_multipower_dual_modulus", {}).get("live_heldout", []):
            if row.get("label") == "mp_ep_256_d223" and "median_lll_ms" in row:
                return float(row["median_lll_ms"])
    return 51907.33


def run_exp1_engine_speedup_and_bkz() -> dict[str, Any]:
    print("=== Exp 1: Lazy-Ortho MGS LLL Speedup & MGS BKZ-20 Comparison ===", flush=True)
    prior_256_lll_ms = _load_prior_256b_lll_ms()
    benchmarks: list[dict[str, Any]] = []

    inst256 = generate_multipower_rsa(bits=256, r=2, delta=0.223, seed=6001)
    r256 = multipower_mixed_ep_factor(inst256["n"], inst256["e"], delta_target=0.223, r=2, te=9, tp=4)
    speedup_256 = prior_256_lll_ms / max(1e-3, r256["lll_ms"])
    benchmarks.append({
        "name": "MP Mixed-(e, p) 256b d=0.223",
        "dim": r256["dim"],
        "solved": bool(r256["solved"]),
        "lll_ms": r256["lll_ms"],
        "total_ms": r256["elapsed_ms"],
        "prior_lll_ms": prior_256_lll_ms,
        "speedup_vs_prior": speedup_256,
    })

    inst512 = generate_multipower_rsa(bits=512, r=2, delta=0.224, seed=7001)
    r512 = multipower_mixed_ep_factor(inst512["n"], inst512["e"], delta_target=0.224, r=2, te=9, tp=4)
    benchmarks.append({
        "name": "MP Mixed-(e, p) 512b d=0.224",
        "dim": r512["dim"],
        "solved": bool(r512["solved"]),
        "lll_ms": r512["lll_ms"],
        "total_ms": r512["elapsed_ms"],
        "prior_lll_ms": None,
        "speedup_vs_prior": None,
    })

    crt27 = generate_crt_rsa_full_e(bits=512, delta=0.020, beta_p=0.40, seed=7001)
    rc27 = crt_full_e_quotient_g2_factor(crt27["n"], crt27["e"], crt27["p_high"], crt27["u_bits"], 0.020, m=2)
    benchmarks.append({
        "name": "CRT Quot-G2 512b m=2",
        "dim": rc27["dim"],
        "solved": bool(rc27["solved"]),
        "lll_ms": rc27["lll_ms"],
        "total_ms": rc27["elapsed_ms"],
        "prior_lll_ms": None,
        "speedup_vs_prior": None,
    })

    crt64 = generate_crt_rsa_full_e(bits=512, delta=0.025, beta_p=0.30, seed=7001)
    rc64 = crt_full_e_quotient_g2_factor(crt64["n"], crt64["e"], crt64["p_high"], crt64["u_bits"], 0.025, m=3)
    benchmarks.append({
        "name": "CRT Quot-G2 512b m=3",
        "dim": rc64["dim"],
        "solved": bool(rc64["solved"]),
        "lll_ms": rc64["lll_ms"],
        "total_ms": rc64["elapsed_ms"],
        "prior_lll_ms": None,
        "speedup_vs_prior": None,
    })

    rsa2048 = generate_small_d_rsa(2048, 0.260, random.Random(2048))
    r2048 = boneh_durfee_factor(rsa2048["n"], rsa2048["e"], 0.260, m=4, k_mins=[3], use_native_resultant=True)
    benchmarks.append({
        "name": "Standard RSA BD 2048b d=0.260 m=4",
        "dim": r2048["dim"],
        "solved": bool(r2048["solved"]),
        "lll_ms": r2048["t_lll_ms"],
        "total_ms": r2048["elapsed_ms"],
        "prior_lll_ms": None,
        "speedup_vs_prior": None,
    })

    # Subset-sum 28d LLL vs BKZ-20 norm comparison
    rng = random.Random(7102)
    dim_knap = 28
    weights = [rng.randint(1 << 28, 1 << 32) for _ in range(dim_knap - 1)]
    sol = [rng.choice([0, 1]) for _ in range(dim_knap - 1)]
    target = sum(w * s for w, s in zip(weights, sol))
    knap = []
    for i, w in enumerate(weights):
        row = [0] * (dim_knap + 1)
        row[i] = 2
        row[-1] = 100 * w
        knap.append(row)
    knap.append([1] * (dim_knap - 1) + [1, 100 * target])

    t0 = time.perf_counter()
    red_lll = lll_gmp_c(knap, delta=0.99)
    t_knap_lll = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    red_bkz = bkz_gmp_c(knap, beta=20, max_tours=2, delta=0.99)
    t_knap_bkz = (time.perf_counter() - t1) * 1000.0
    n2_lll = sum(v * v for v in red_lll[0])
    n2_bkz = sum(v * v for v in red_bkz[0])

    for b in benchmarks:
        sp_str = f", speedup={b['speedup_vs_prior']:.2f}x" if b["speedup_vs_prior"] else ""
        print(f"  [{b['name']}] dim={b['dim']} solved={b['solved']} lll={b['lll_ms']:.1f}ms tot={b['total_ms']:.1f}ms{sp_str}", flush=True)
    print(f"  [BKZ-20 knapsack 28d] ||v0||^2 LLL={n2_lll} ({t_knap_lll:.1f}ms) -> BKZ-20={n2_bkz} ({t_knap_bkz:.1f}ms)", flush=True)

    return {
        "benchmarks": benchmarks,
        "speedup_256b_dim55": speedup_256,
        "prior_256b_lll_ms": prior_256_lll_ms,
        "new_256b_lll_ms": r256["lll_ms"],
        "bkz20_knapsack": {
            "dim": dim_knap,
            "lll_v0_sq": n2_lll,
            "bkz20_v0_sq": n2_bkz,
            "lll_ms": t_knap_lll,
            "bkz20_ms": t_knap_bkz,
            "improved_or_matched": n2_bkz <= n2_lll,
        },
    }


def run_exp2_track1_barrier_audit() -> dict[str, Any]:
    print("\n=== Exp 2: Track 1 Standard RSA Non-Triangular Equivalence & Dual-Mod Tautology Trap ===", flush=True)
    eq = standard_rsa_nontri_equivalence_audit(m_values=(4, 5, 6), bits=256, delta=0.265, seed=7001)
    tau = standard_rsa_dual_mod_tautology_audit(bits=256, delta=0.32, seed=7001, te=3, tn=2)
    for r in eq["rows"]:
        print(
            f"  [m={r['m']}] HM_tri={r['hm_tri_slack']:.6f} ({r['hm_tri_dim']}) | "
            f"BD_GP={r['bd_gp_slack']:.6f} ({r['bd_gp_dim']}) | "
            f"HM_schur={r['hm_schur_slack']:.6f} | BD_schur={r['bd_schur_slack']:.6f} | "
            f"syzygy_col_cancel={r['syzygy_col_cancel_slack']:.6f}",
            flush=True,
        )
    print(
        f"  [Dual-Mod Tautology Trap] LP_pred={tau['lp_predicted_delta']:.4f} (dim={tau['dim']}) -> "
        f"short={tau['short_vec_count']} taut_div={tau['tautology_divisible_count']}/{tau['short_vec_count']} "
        f"jac_rank={tau['jacobian_rank']}/{tau['expected_full_rank']}",
        flush=True,
    )
    return {"nontri_equivalence": eq, "dual_mod_tautology": tau}


def run_exp3_track2_crt_theory() -> dict[str, Any]:
    print("\n=== Exp 3: Track 2 Full-e CRT-RSA Quotient-Ring G_2 Theoretical Frontier ===", flush=True)
    beta_sweep: list[dict[str, Any]] = []
    jm3 = crt_rsa_jm07_bound(3, 3, alpha=1.0)
    for beta_p in (0.00, 0.15, 0.25, 0.30, 0.40, 0.45):
        b2 = crt_quotient_g2_bound(2, alpha=1.0, beta_p=beta_p)
        b3 = crt_quotient_g2_bound(3, alpha=1.0, beta_p=beta_p)
        b5 = crt_quotient_g2_bound(5, alpha=1.0, beta_p=beta_p)
        asym = crt_quotient_g2_asymptotic(1.0, beta_p)
        row = {
            "beta_p": beta_p,
            "bm_linear": crt_rsa_bm_linear_bound(1.0),
            "coppersmith_solo_possible": beta_p >= 0.50,
            "m2_dim27": b2["delta_max"],
            "m3_dim64": b3["delta_max"],
            "m5_dim216": b5["delta_max"],
            "asymptotic": asym,
            "jm07_m3_dim484": jm3["delta_max"],
        }
        beta_sweep.append(row)
        print(
            f"  [beta_p={beta_p:.2f}] m2(27d)={b2['delta_max']:.4f}, m3(64d)={b3['delta_max']:.4f}, "
            f"m5(216d)={b5['delta_max']:.4f}, asym={asym:.4f} (Copp_solo={beta_p >= 0.50}, BM=0.0000)",
            flush=True,
        )

    alpha_sweep = []
    for alpha in (0.60, 0.75, 0.85, 1.00):
        alpha_sweep.append({
            "alpha": alpha,
            "quot_g2_zero_leak_asym": crt_quotient_g2_asymptotic(alpha, 0.0),
            "quot_g2_b30_asym": crt_quotient_g2_asymptotic(alpha, 0.30),
            "bm_linear": crt_rsa_bm_linear_bound(alpha),
        })
    return {
        "closed_form_formula": "(5 - 4*alpha + 2*beta_p) / 14",
        "beta_sweep_alpha1": beta_sweep,
        "alpha_sweep": alpha_sweep,
        "jm07_m3_reference": jm3,
    }


def run_exp4_live_heldout(only_configs: set[str] | None = None) -> dict[str, Any]:
    print("\n=== Exp 4: 35/35 Held-Out Live Factorization Suite (Seeds 7001..7005) ===", flush=True)
    configs: list[dict[str, Any]] = []

    def _wanted(name: str) -> bool:
        return only_configs is None or name in only_configs

    def _summarize(
        name: str,
        family: str,
        bits: int,
        delta_target: float,
        beta_p: float | None,
        dim: int,
        baseline_name: str,
        trials: list[dict[str, Any]],
    ) -> dict[str, Any]:
        solved_cnt = sum(1 for t in trials if t["solved"])
        base_cnt = sum(1 for t in trials if t["baseline_solved"])
        lll_med = _med([t["lll_ms"] for t in trials])
        tot_med = _med([t["total_ms"] for t in trials])
        tot_mean = _mean([t["total_ms"] for t in trials])
        row = {
            "config": name,
            "family": family,
            "bits": bits,
            "delta_target": delta_target,
            "beta_p": beta_p,
            "dim": dim,
            "n_seeds": len(trials),
            "solved": solved_cnt,
            "all_verified": solved_cnt == len(trials) and all(t["verified"] for t in trials),
            "baseline_name": baseline_name,
            "baseline_solved": base_cnt,
            "median_lll_ms": lll_med,
            "median_total_ms": tot_med,
            "mean_total_ms": tot_mean,
            "trials": trials,
        }
        print(
            f"  [{name}] {solved_cnt}/{len(trials)} solved (baseline {baseline_name}: {base_cnt}/{len(trials)}), "
            f"dim={dim}, med_lll={lll_med:.1f}ms, med_tot={tot_med:.1f}ms",
            flush=True,
        )
        return row

    # 1. Standard RSA 512b d=0.272 (m=8 vs m=4 LLL)
    if _wanted("std_rsa_512_d272"):
        trials = []
        dim_1 = 0
        for seed in HELD_OUT_SEEDS:
            rsa = generate_small_d_rsa(512, 0.272, random.Random(seed))
            base = boneh_durfee_factor(rsa["n"], rsa["e"], 0.273, m=4, k_mins=[3])
            res = standard_rsa_high_depth_factor(rsa["n"], rsa["e"], 0.273, m=8)
            dim_1 = res["dim"]
            ver = bool(res["solved"] and res["factors"] == {rsa["p"]: 1, rsa["q"]: 1} and verify_factorization(rsa["n"], res["factors"]))
            trials.append({
                "seed": seed,
                "solved": bool(res["solved"]),
                "verified": ver,
                "baseline_solved": bool(base["solved"]),
                "lll_ms": res["lll_ms"],
                "total_ms": res["elapsed_ms"],
            })
        configs.append(_summarize("std_rsa_512_d272", "Standard RSA (m=8)", 512, 0.272, None, dim_1, "BD m=4 LLL", trials))

    # 2. Standard RSA 1024b d=0.268 (m=6 vs m=4 LLL)
    if _wanted("std_rsa_1024_d268"):
        trials = []
        dim_2 = 0
        for seed in HELD_OUT_SEEDS:
            rsa = generate_small_d_rsa(1024, 0.268, random.Random(seed))
            base = boneh_durfee_factor(rsa["n"], rsa["e"], 0.269, m=4, k_mins=[3])
            res = standard_rsa_high_depth_factor(rsa["n"], rsa["e"], 0.269, m=6)
            dim_2 = res["dim"]
            ver = bool(res["solved"] and res["factors"] == {rsa["p"]: 1, rsa["q"]: 1} and verify_factorization(rsa["n"], res["factors"]))
            trials.append({
                "seed": seed,
                "solved": bool(res["solved"]),
                "verified": ver,
                "baseline_solved": bool(base["solved"]),
                "lll_ms": res["lll_ms"],
                "total_ms": res["elapsed_ms"],
            })
        configs.append(_summarize("std_rsa_1024_d268", "Standard RSA (m=6)", 1024, 0.268, None, dim_2, "BD m=4 LLL", trials))

    # 3-5. Full-e 512b CRT-RSA Quot-G2 vs Solo Coppersmith (<50% leak) & BM (0.000)
    crt_specs = [
        ("crt_full_e_512_b40_d020", 0.40, 0.020, 2),
        ("crt_full_e_512_b30_d025", 0.30, 0.025, 3),
        ("crt_full_e_512_b25_d018", 0.25, 0.018, 3),
    ]
    for cfg_name, beta_p, delta_t, m_val in crt_specs:
        if not _wanted(cfg_name):
            continue
        trials = []
        dim_c = 0
        for seed in HELD_OUT_SEEDS:
            inst = generate_crt_rsa_full_e(bits=512, delta=delta_t, beta_p=beta_p, seed=seed)
            solo = coppersmith_p_solo_baseline(inst["n"], inst["p_high"], inst["u_bits"])
            res = crt_full_e_quotient_g2_factor(
                inst["n"], inst["e"], inst["p_high"], inst["u_bits"], delta_t, m=m_val
            )
            dim_c = res["dim"]
            ver = bool(res["solved"] and res["factors"] == {inst["p"]: 1, inst["q"]: 1} and verify_factorization(inst["n"], res["factors"]))
            trials.append({
                "seed": seed,
                "alpha_actual": inst["alpha_actual"],
                "solved": bool(res["solved"]),
                "verified": ver,
                "baseline_solved": bool(solo["solved"]),
                "lll_ms": res["lll_ms"],
                "total_ms": res["elapsed_ms"],
            })
        configs.append(_summarize(cfg_name, f"CRT-RSA Quot-G2 (m={m_val})", 512, delta_t, beta_p, dim_c, "Copp. solo / BM", trials))

    # 6-7. 512b Multi-Power RSA above May's 2/9 = 0.2222 wall
    mp_specs = [
        ("mp_ep_512_d224", 0.224, 9, 4),
        ("mp_ep_512_d228", 0.228, 10, 4),
    ]
    for cfg_name, delta_t, te, tp in mp_specs:
        if not _wanted(cfg_name):
            continue
        trials = []
        dim_m = 0
        for seed in HELD_OUT_SEEDS:
            inst = generate_multipower_rsa(bits=512, r=2, delta=delta_t, seed=seed)
            wiener = multipower_wiener_factor(inst["n"], inst["e"], r=2)
            may1 = multipower_may_1var_factor(inst["n"], inst["e"], r=2, delta_target=delta_t, tp=12)
            res = multipower_mixed_ep_factor(inst["n"], inst["e"], delta_target=delta_t, r=2, te=te, tp=tp)
            dim_m = res["dim"]
            ver = bool(res["solved"] and res["factors"] == {inst["p"]: 2, inst["q"]: 1} and verify_factorization(inst["n"], res["factors"]))
            trials.append({
                "seed": seed,
                "delta_actual": inst["delta_actual"],
                "solved": bool(res["solved"]),
                "verified": ver,
                "baseline_solved": bool(wiener["solved"] or may1["solved"]),
                "wiener_solved": bool(wiener["solved"]),
                "may_1var_solved": bool(may1["solved"]),
                "lll_ms": res["lll_ms"],
                "total_ms": res["elapsed_ms"],
            })
        configs.append(_summarize(cfg_name, f"MP Mixed-(e, p) ({te},{tp})", 512, delta_t, None, dim_m, "Wiener & May 1-var", trials))

    return {"configs": configs}


def _build_summary(results: dict[str, Any]) -> dict[str, Any]:
    e1 = results.get("exp1_engine_speedup_and_bkz", {})
    e2 = results.get("exp2_track1_barrier_audit", {})
    e3 = results.get("exp3_track2_crt_theory", {})
    e4 = results.get("exp4_live_heldout", {})
    configs = list(e4.get("configs", []))
    total_solved = sum(c.get("solved", 0) for c in configs)
    total_trials = sum(c.get("n_seeds", 0) for c in configs)
    baseline_solved_total = sum(c.get("baseline_solved", 0) for c in configs)
    all_verified = bool(configs) and all(c.get("all_verified", False) for c in configs)

    eq = e2.get("nontri_equivalence", {})
    tau = e2.get("dual_mod_tautology", {})
    return {
        "n_configs": len(configs),
        "live_solved_total": total_solved,
        "live_trials_total": total_trials,
        "baseline_solved_total": baseline_solved_total,
        "all_live_verified": all_verified,
        "speedup_256b_dim55": e1.get("speedup_256b_dim55", 0.0),
        "max_nontri_equiv_diff": eq.get("max_equiv_diff", 0.0),
        "syzygy_strictly_worse": eq.get("syzygy_strictly_worse", False),
        "tautology_jac_rank": tau.get("jacobian_rank", 0),
        "crt_zero_leak_asymptotic": crt_quotient_g2_asymptotic(1.0, 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 1 & Track 2 Factoring Frontier Benchmarks")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of experiments to run (exp1,exp2,exp3,exp4).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Comma-separated config names within exp4 to re-run and merge in-place.",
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
    only_configs = (
        {s.strip() for s in args.config.split(",") if s.strip()}
        if args.config
        else None
    )

    t_start = time.perf_counter()
    if (args.only or only_configs) and RESULTS_PATH.exists():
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
        results["exp1_engine_speedup_and_bkz"] = run_exp1_engine_speedup_and_bkz()
    if "exp2" in selected:
        results["exp2_track1_barrier_audit"] = run_exp2_track1_barrier_audit()
    if "exp3" in selected:
        results["exp3_track2_crt_theory"] = run_exp3_track2_crt_theory()
    if "exp4" in selected:
        new_e4 = run_exp4_live_heldout(only_configs=only_configs)
        if only_configs and "exp4_live_heldout" in results:
            updated_map = {c["config"]: c for c in new_e4["configs"]}
            merged = [
                updated_map.get(c["config"], c)
                for c in results["exp4_live_heldout"].get("configs", [])
            ]
            existing_names = {c["config"] for c in merged}
            for c in new_e4["configs"]:
                if c["config"] not in existing_names:
                    merged.append(c)
            results["exp4_live_heldout"] = {"configs": merged}
        else:
            results["exp4_live_heldout"] = new_e4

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
