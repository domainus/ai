"""Benchmark suite for Option 3 Engine Upgrade & Path 3 Classical/Regev Frontier."""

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
from research.factoring.math_utils import sieve_primes
from research.factoring.mv_frontiers import generate_multipower_rsa
from research.factoring.native_lll import lll_gmp_c
from research.factoring.nontri_and_crt_frontiers import (
    crt_full_e_quotient_g2_factor,
    generate_crt_rsa_full_e,
)
from research.factoring.regev_2023 import (
    _check_regev_vector,
    generate_oracle_friendly_semiprime,
    regev_oracle_dual_samples,
)
from research.factoring.regev_classical_lab import (
    _build_regev_dual_lattice,
    fejer_proximity_surrogate_audit,
    hybrid_l0_syndrome_denoise_audit,
    jacobi_parity_fft_audit,
    regev_corrupted_shot_audit,
    regev_high_dim_live_factor,
    regev_oversampling_and_bkz_sweep,
    regev_quantized_phase_sweep,
    smooth_subgroup_projection_audit,
    zero_collision_spectral_flatness_audit,
)
from research.factoring.unravel_solvers import multipower_mixed_ep_factor

ROOT = Path(__file__).resolve().parents[2]
UNRAVEL_JSON = ROOT / "results" / "factoring_unravel_discover.json"
NONTRI_JSON = ROOT / "results" / "factoring_nontri_and_crt.json"
RESULTS_PATH = ROOT / "results" / "factoring_regev_classical_lab.json"
HELD_OUT_SEEDS = (8001, 8002, 8003, 8004, 8005)
SWEEP_SEEDS = (8001, 8002, 8003)


def _med(vals: list[float]) -> float:
    return float(statistics.median(vals)) if vals else 0.0


def _mean(vals: list[float]) -> float:
    return float(statistics.mean(vals)) if vals else 0.0


def _load_coppersmith_baselines() -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "orig_256b_dim55_ms": None,
        "MP Mixed-(e, p) 256b d=0.223": None,
        "MP Mixed-(e, p) 512b d=0.224": None,
        "CRT Quot-G2 512b m=3": None,
        "Standard RSA BD 2048b d=0.260 m=4": None,
    }
    if UNRAVEL_JSON.exists():
        u = json.loads(UNRAVEL_JSON.read_text())
        for row in u.get("exp2_multipower_dual_modulus", {}).get("live_heldout", []):
            if row.get("label") == "mp_ep_256_d223" and "median_lll_ms" in row:
                out["orig_256b_dim55_ms"] = float(row["median_lll_ms"])
    if NONTRI_JSON.exists():
        nt = json.loads(NONTRI_JSON.read_text())
        for b in nt.get("exp1_engine_speedup_and_bkz", {}).get("benchmarks", []):
            name = b.get("name")
            if name in out and b.get("lll_ms") is not None:
                out[name] = float(b["lll_ms"])
    return out


def run_exp1_option3_engine_speedup() -> dict[str, Any]:
    print("=== Exp 1: Option 3 Engine Speedup (Batch-U + mpf_get_d_2exp + 80-bit LD) ===", flush=True)
    prior = _load_coppersmith_baselines()
    rows: list[dict[str, Any]] = []

    # 1. Coppersmith benchmarks against saved prior Lazy-Ortho baselines
    inst256 = generate_multipower_rsa(bits=256, r=2, delta=0.223, seed=6001)
    r256 = multipower_mixed_ep_factor(inst256["n"], inst256["e"], delta_target=0.223, r=2, te=9, tp=4)
    p256 = prior["MP Mixed-(e, p) 256b d=0.223"]
    orig256 = prior["orig_256b_dim55_ms"]
    rows.append({
        "name": "MP Mixed-(e, p) 256b 55d",
        "family": "Coppersmith",
        "dim": r256["dim"],
        "solved": bool(r256["solved"]),
        "prior_ms": p256,
        "orig_ms": orig256,
        "opt3_ms": float(r256["lll_ms"]),
        "speedup_vs_prior": (p256 / r256["lll_ms"]) if p256 else None,
        "speedup_vs_orig": (orig256 / r256["lll_ms"]) if orig256 else None,
    })

    inst512 = generate_multipower_rsa(bits=512, r=2, delta=0.224, seed=7001)
    r512 = multipower_mixed_ep_factor(inst512["n"], inst512["e"], delta_target=0.224, r=2, te=9, tp=4)
    p512 = prior["MP Mixed-(e, p) 512b d=0.224"]
    rows.append({
        "name": "MP Mixed-(e, p) 512b 55d",
        "family": "Coppersmith",
        "dim": r512["dim"],
        "solved": bool(r512["solved"]),
        "prior_ms": p512,
        "orig_ms": None,
        "opt3_ms": float(r512["lll_ms"]),
        "speedup_vs_prior": (p512 / r512["lll_ms"]) if p512 else None,
        "speedup_vs_orig": None,
    })

    crt64 = generate_crt_rsa_full_e(bits=512, delta=0.025, beta_p=0.30, seed=7001)
    rc64 = crt_full_e_quotient_g2_factor(crt64["n"], crt64["e"], crt64["p_high"], crt64["u_bits"], 0.025, m=3)
    pc64 = prior["CRT Quot-G2 512b m=3"]
    rows.append({
        "name": "CRT Quot-G2 512b 64d",
        "family": "Coppersmith",
        "dim": rc64["dim"],
        "solved": bool(rc64["solved"]),
        "prior_ms": pc64,
        "orig_ms": None,
        "opt3_ms": float(rc64["lll_ms"]),
        "speedup_vs_prior": (pc64 / rc64["lll_ms"]) if pc64 else None,
        "speedup_vs_orig": None,
    })

    rsa2048 = generate_small_d_rsa(2048, 0.260, random.Random(2048))
    r2048 = boneh_durfee_factor(rsa2048["n"], rsa2048["e"], 0.260, m=4, k_mins=[3], use_native_resultant=True)
    p2048 = prior["Standard RSA BD 2048b d=0.260 m=4"]
    rows.append({
        "name": "Std RSA BD 2048b 17d",
        "family": "Coppersmith",
        "dim": r2048["dim"],
        "solved": bool(r2048["solved"]),
        "prior_ms": p2048,
        "orig_ms": None,
        "opt3_ms": float(r2048["t_lll_ms"]),
        "speedup_vs_prior": (p2048 / r2048["t_lll_ms"]) if p2048 else None,
        "speedup_vs_orig": None,
    })

    # 2. High-dim Regev benchmarks: live mpf+BatchU (prec=384) vs LD80+BatchU (prec=0)
    regev_specs = [
        ("Regev 128b 64d", 128, 16, 48, 36, -24.0, 8001),
        ("Regev 128b 100d", 128, 16, 84, 36, -24.0, 8001),
        ("Regev 128b 120d", 128, 20, 100, 36, -24.0, 8001),
        ("Regev 256b 88d", 256, 22, 66, 48, -40.0, 8257),
    ]
    for label, bits, d, m_samp, s_bits, lg_sig, seed in regev_specs:
        n_b, p_b, q_b = generate_oracle_friendly_semiprime(bits, random.Random(seed))
        prs = [pr for pr in sieve_primes(600) if math.gcd(pr, n_b) == 1][:d]
        S = 1 << s_bits
        W = regev_oracle_dual_samples(p_b, q_b, prs, m_samp, 2.0 ** lg_sig, S, random.Random(seed))
        B = _build_regev_dual_lattice(W, S)

        t0 = time.perf_counter()
        R_mpf = lll_gmp_c(B, delta=0.99, prec_bits=384)
        mpf_ms = (time.perf_counter() - t0) * 1000.0
        ok_mpf = any(_check_regev_vector(n_b, prs, r[:d])[1] is not None for r in R_mpf)

        t1 = time.perf_counter()
        R_ld = lll_gmp_c(B, delta=0.99)
        ld_ms = (time.perf_counter() - t1) * 1000.0
        ok_ld = any(_check_regev_vector(n_b, prs, r[:d])[1] is not None for r in R_ld)

        rows.append({
            "name": label,
            "family": "Regev",
            "dim": d + m_samp,
            "solved": bool(ok_ld and ok_mpf),
            "prior_ms": mpf_ms,
            "orig_ms": None,
            "opt3_ms": ld_ms,
            "speedup_vs_prior": mpf_ms / max(1e-3, ld_ms),
            "speedup_vs_orig": None,
        })

    for row in rows:
        sp_s = f"{row['speedup_vs_prior']:.2f}x" if row["speedup_vs_prior"] else "-"
        print(
            f"  [{row['name']}] dim={row['dim']:3d} solved={row['solved']} "
            f"prior={row['prior_ms']:.1f}ms -> opt3={row['opt3_ms']:.1f}ms ({sp_s})",
            flush=True,
        )

    r100 = next(r for r in rows if r["name"] == "Regev 128b 100d")
    r256_c = next(r for r in rows if r["name"] == "MP Mixed-(e, p) 256b 55d")
    r512_c = next(r for r in rows if r["name"] == "MP Mixed-(e, p) 512b 55d")
    return {
        "rows": rows,
        "regev_100d_speedup": r100["speedup_vs_prior"],
        "regev_100d_ms": r100["opt3_ms"],
        "copp_256b_cum_speedup": r256_c["speedup_vs_orig"],
        "copp_256b_ms": r256_c["opt3_ms"],
        "copp_512b_speedup": r512_c["speedup_vs_prior"],
        "copp_512b_ms": r512_c["opt3_ms"],
    }


def run_exp2_classical_surrogate_audits() -> dict[str, Any]:
    print("\n=== Exp 2: Path 3 Part A — Classical Surrogate Audits (5 Seeds, Zero-Leak) ===", flush=True)
    zc_runs = [zero_collision_spectral_flatness_audit(seed=s) for s in HELD_OUT_SEEDS]
    fe_runs = [fejer_proximity_surrogate_audit(seed=s) for s in HELD_OUT_SEEDS]
    ja_runs = [jacobi_parity_fft_audit(seed=s) for s in HELD_OUT_SEEDS]
    sm_runs = [smooth_subgroup_projection_audit(seed=s) for s in HELD_OUT_SEEDS]
    hy_runs = [hybrid_l0_syndrome_denoise_audit(seed=s) for s in HELD_OUT_SEEDS]

    summary = {
        "zero_collision_exact_err_max": max(r["exact_identity_max_err"] for r in zc_runs),
        "zero_collision_clean_snr_mean": _mean([r["clean_snr"] for r in zc_runs]),
        "zero_collision_clean_z_max_abs": max(abs(r["clean_z_score"]) for r in zc_runs),
        "zero_collision_clean_signals": sum(1 for r in zc_runs if r["clean_has_signal"]),
        "collision_injected_snr_mean": _mean([r["coll_snr"] for r in zc_runs]),
        "collision_injected_z_min": min(r["coll_z_score"] for r in zc_runs),
        "fejer_snr_mean": _mean([r["snr"] for r in fe_runs]),
        "fejer_z_max_abs": max(abs(r["z_score"]) for r in fe_runs),
        "fejer_signals": sum(1 for r in fe_runs if r["has_significant_signal"]),
        "jacobi_exact_count": sum(1 for r in ja_runs if r["parity_only_exact"]),
        "jacobi_peak_power_min": min(r["peak_power"] for r in ja_runs),
        "jacobi_non_peak_max": max(r["non_peak_max"] for r in ja_runs),
        "smooth_pm1_factored_count": sum(1 for r in sm_runs if r["smooth_factored"]),
        "smooth_unconstrained_factored_count": sum(1 for r in sm_runs if r["unconstrained_factored"]),
        "hybrid_l0_trivial_only_count": sum(1 for r in hy_runs if r["trivial_rels_cannot_factor_alone"]),
        "hybrid_l0_noise_ratio_mean": _mean([r["empirical_noise_ratio"] for r in hy_runs]),
        "hybrid_l0_noise_ratio_theo": hy_runs[0]["theoretical_noise_ratio"],
        "hybrid_l0_raw_med_log2_sigma": _med(
            [r["raw_max_log2_sigma"] for r in hy_runs if r["raw_max_log2_sigma"] is not None]
        ),
        "hybrid_l0_den_med_log2_sigma": _med(
            [r["denoised_max_log2_sigma"] for r in hy_runs if r["denoised_max_log2_sigma"] is not None]
        ),
        "hybrid_l0_gain_med_bits": _med([r["gain_bits"] for r in hy_runs]),
        "hybrid_l0_denoised_solved_count": sum(
            1 for r in hy_runs if r["denoised_max_log2_sigma"] is not None
        ),
        "n_seeds": len(HELD_OUT_SEEDS),
    }

    print(
        f"  [Zero-Collision DFT] exact_err={summary['zero_collision_exact_err_max']:.2e} | "
        f"clean_SNR={summary['zero_collision_clean_snr_mean']:.3f} (sig={summary['zero_collision_clean_signals']}/5) | "
        f"coll_SNR={summary['collision_injected_snr_mean']:.2f}x",
        flush=True,
    )
    print(
        f"  [Fejer a=1..64] SNR={summary['fejer_snr_mean']:.3f} (max|z|={summary['fejer_z_max_abs']:.2f}, sig={summary['fejer_signals']}/5)",
        flush=True,
    )
    print(
        f"  [Jacobi FFT] exact_mod2={summary['jacobi_exact_count']}/5 (peak>={summary['jacobi_peak_power_min']:.6f})",
        flush=True,
    )
    print(
        f"  [Smooth Subgroup] smooth={summary['smooth_pm1_factored_count']}/5 vs unconst={summary['smooth_unconstrained_factored_count']}/5",
        flush=True,
    )
    print(
        f"  [Hybrid L0 Syndrome (48b unconst)] ratio={summary['hybrid_l0_noise_ratio_mean']:.3f} (theo={summary['hybrid_l0_noise_ratio_theo']:.3f}) | "
        f"den_solved={summary['hybrid_l0_denoised_solved_count']}/5 med_den={summary['hybrid_l0_den_med_log2_sigma']:.1f}b",
        flush=True,
    )
    return {
        "summary": summary,
        "zero_collision": zc_runs,
        "fejer": fe_runs,
        "jacobi": ja_runs,
        "smooth_subgroup": sm_runs,
        "hybrid_l0_syndrome": hy_runs,
    }


def run_exp3_regev_noise_quant_ransac() -> dict[str, Any]:
    print("\n=== Exp 3: Path 3 Part B — Oversampling, BKZ-20, Quantization & RANSAC Audits ===", flush=True)

    # 1. 64b Unconstrained Balanced Oversampling + BKZ-20 Sweep (d=8)
    s64_runs = [
        regev_oversampling_and_bkz_sweep(
            bits=64,
            d=8,
            m_values=(12, 16, 24, 32),
            log2_sigma_values=[0.5 * k for k in range(-44, -22)],
            seed=s,
            run_bkz=True,
            beta=20,
            max_tours=2,
        )
        for s in SWEEP_SEEDS
    ]
    curve_64b: list[dict[str, Any]] = []
    for idx, m_samp in enumerate((12, 16, 24, 32)):
        lv = [r["rows"][idx]["lll_max_log2_sigma"] for r in s64_runs if r["rows"][idx]["lll_max_log2_sigma"] is not None]
        bv = [r["rows"][idx]["bkz_max_log2_sigma"] for r in s64_runs if r["rows"][idx]["bkz_max_log2_sigma"] is not None]
        lm = [r["rows"][idx]["median_lll_ms"] for r in s64_runs]
        curve_64b.append({
            "m_samp": m_samp,
            "dim": 8 + m_samp,
            "lll_med_log2_sigma": _med(lv),
            "bkz_med_log2_sigma": _med(bv),
            "median_lll_ms": _med(lm),
        })

    # 2. 96b Semiprime Oversampling + BKZ-20 Sweep (d=12)
    s96_runs = [
        regev_oversampling_and_bkz_sweep(
            bits=96,
            d=12,
            m_values=(18, 24, 36, 48),
            log2_sigma_values=[0.5 * k for k in range(-44, -24)],
            seed=s,
            run_bkz=True,
            beta=20,
            max_tours=2,
        )
        for s in SWEEP_SEEDS
    ]
    curve_96b: list[dict[str, Any]] = []
    for idx, m_samp in enumerate((18, 24, 36, 48)):
        lv = [r["rows"][idx]["lll_max_log2_sigma"] for r in s96_runs if r["rows"][idx]["lll_max_log2_sigma"] is not None]
        bv = [r["rows"][idx]["bkz_max_log2_sigma"] for r in s96_runs if r["rows"][idx]["bkz_max_log2_sigma"] is not None]
        lm = [r["rows"][idx]["median_lll_ms"] for r in s96_runs]
        curve_96b.append({
            "m_samp": m_samp,
            "dim": 12 + m_samp,
            "lll_med_log2_sigma": _med(lv) if lv else None,
            "bkz_med_log2_sigma": _med(bv) if bv else None,
            "median_lll_ms": _med(lm),
        })

    # 3. Coarse-bit Quantization Across 64b (unconstrained), 96b, 128b
    q_specs = [
        ("64b Unconst (d=8, m=24)", 64, 8, 24, (7, 8, 9, 10, 11, 12, 14)),
        ("96b (d=12, m=36)", 96, 12, 36, (8, 10, 11, 12, 14, 16)),
        ("128b (d=16, m=48)", 128, 16, 48, (10, 12, 13, 14, 15, 16, 18)),
    ]
    quant_summary: list[dict[str, Any]] = []
    for label, bits, d, m_samp, q_list in q_specs:
        q_runs = [
            regev_quantized_phase_sweep(
                bits=bits, d=d, m_samp=m_samp, q_bits_list=q_list, seed=s, run_bkz=True, beta=20, max_tours=2
            )
            for s in SWEEP_SEEDS
        ]
        ql = [r["q_min_lll"] for r in q_runs if r["q_min_lll"] is not None]
        qb = [r["q_min_bkz"] for r in q_runs if r["q_min_bkz"] is not None]
        q_med_lll = int(round(_med([float(v) for v in ql]))) if ql else None
        q_med_bkz = int(round(_med([float(v) for v in qb]))) if qb else None
        quant_summary.append({
            "label": label,
            "bits": bits,
            "d": d,
            "m_samp": m_samp,
            "dim": d + m_samp,
            "unconstrained": bits <= 64,
            "q_min_lll_med": q_med_lll,
            "q_min_bkz_med": q_med_bkz,
            "min_total_bits": (d * q_med_bkz) if q_med_bkz is not None else None,
            "n_seeds": len(SWEEP_SEEDS),
        })

    # 4. Corrupted-Shot RANSAC vs Naive LLL on 64b Unconstrained (5 seeds)
    bad_fracs = (0.10, 0.20, 0.25, 0.35, 0.45)
    ransac_runs = [
        regev_corrupted_shot_audit(
            bits=64, d=8, m_total=36, bad_fracs=bad_fracs, m_sub=12, log2_sigma=-18.0, max_trials=300, seed=s
        )
        for s in HELD_OUT_SEEDS
    ]
    ransac_summary: list[dict[str, Any]] = []
    for idx, bf in enumerate(bad_fracs):
        nv_ok = sum(1 for r in ransac_runs if r["rows"][idx]["naive_solved"])
        rn_ok = sum(1 for r in ransac_runs if r["rows"][idx]["ransac_solved"])
        trs = [float(r["rows"][idx]["trials_used"]) for r in ransac_runs if r["rows"][idx]["ransac_solved"]]
        tms = [r["rows"][idx]["ransac_ms"] for r in ransac_runs if r["rows"][idx]["ransac_solved"]]
        ransac_summary.append({
            "bad_frac": bf,
            "n_bad": ransac_runs[0]["rows"][idx]["n_bad"],
            "m_total": 36,
            "naive_solved": nv_ok,
            "ransac_solved": rn_ok,
            "n_seeds": len(HELD_OUT_SEEDS),
            "med_trials": int(round(_med(trs))) if trs else 300,
            "med_ms": _med(tms),
        })

    for row in curve_64b:
        print(
            f"  [64b Unconst m={row['m_samp']}] LLL={row['lll_med_log2_sigma']:.1f}b BKZ-20={row['bkz_med_log2_sigma']:.1f}b ({row['median_lll_ms']:.1f}ms)",
            flush=True,
        )
    for row in quant_summary:
        print(
            f"  [Quant {row['label']}] q_min_lll={row['q_min_lll_med']}b q_min_bkz={row['q_min_bkz_med']}b (total={row['min_total_bits']}b)",
            flush=True,
        )
    for row in ransac_summary:
        print(
            f"  [RANSAC bad={int(100*row['bad_frac']):2d}%] naive={row['naive_solved']}/5 vs RANSAC={row['ransac_solved']}/5 (med trials={row['med_trials']}, {row['med_ms']:.0f}ms)",
            flush=True,
        )

    return {
        "oversampling_64b": curve_64b,
        "oversampling_96b": curve_96b,
        "quantized_phase": quant_summary,
        "corrupted_shot_ransac": ransac_summary,
        "oversampling_gain_64b_bits": (curve_64b[-1]["lll_med_log2_sigma"] - curve_64b[0]["lll_med_log2_sigma"]),
    }


def run_exp4_live_high_dim_regev() -> dict[str, Any]:
    print("\n=== Exp 4: Held-Out High-Dim Live Regev Factorizations (64b–256b, 5 Seeds) ===", flush=True)
    specs = [
        ("64b Unconst (q=12b)", 64, 8, 24, 12, -100.0, False),
        ("96b Regev 48d", 96, 12, 36, 28, -20.0, False),
        ("128b Regev 64d", 128, 16, 48, 36, -24.0, False),
        ("128b Regev 100d", 128, 16, 84, 36, -24.0, False),
        ("160b Regev 72d", 160, 18, 54, 40, -28.0, False),
        ("256b Regev 88d", 256, 22, 66, 48, -40.0, False),
    ]
    configs: list[dict[str, Any]] = []
    tot_solved = 0
    tot_trials = 0

    for label, bits, d, m_samp, s_bits, lg_sig, use_bkz in specs:
        runs = [
            regev_high_dim_live_factor(
                bits=bits, d=d, m_samp=m_samp, s_bits=s_bits, log2_sigma=lg_sig, use_bkz=use_bkz, seed=s
            )
            for s in HELD_OUT_SEEDS
        ]
        n_ok = sum(1 for r in runs if r["solved"])
        n_ver = sum(1 for r in runs if r["verified"])
        med_lll = _med([r["lll_ms"] for r in runs])
        med_or = _med([r["oracle_ms"] for r in runs])
        tot_solved += n_ok
        tot_trials += len(runs)
        unconst = bool(runs[0]["unconstrained"])
        configs.append({
            "label": label,
            "bits": bits,
            "d": d,
            "m_samp": m_samp,
            "dim": d + m_samp,
            "s_bits": s_bits,
            "log2_sigma": lg_sig,
            "unconstrained": unconst,
            "solved": n_ok,
            "verified": n_ver,
            "n_seeds": len(runs),
            "median_lll_ms": med_lll,
            "median_oracle_ms": med_or,
        })
        tag = "unconst" if unconst else "oracle-p1"
        print(
            f"  [{label}] dim={d+m_samp:3d} S=2^{s_bits:2d} ({tag}): "
            f"solved={n_ok}/{len(runs)} verified={n_ver}/{len(runs)} med_lll={med_lll:.1f}ms",
            flush=True,
        )

    return {
        "configs": configs,
        "total_solved": tot_solved,
        "total_trials": tot_trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Option 3 & Path 3 Regev Benchmark Suite")
    parser.add_argument("--only", type=str, default="exp1,exp2,exp3,exp4")
    args = parser.parse_args()
    wanted = {x.strip() for x in args.only.split(",") if x.strip()}

    t0 = time.perf_counter()
    existing: dict[str, Any] = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}

    out: dict[str, Any] = {
        "meta": {
            "held_out_seeds": list(HELD_OUT_SEEDS),
            "sweep_seeds": list(SWEEP_SEEDS),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }
    out["exp1_option3_engine_speedup"] = (
        run_exp1_option3_engine_speedup() if "exp1" in wanted else existing.get("exp1_option3_engine_speedup", {})
    )
    out["exp2_classical_surrogate_audits"] = (
        run_exp2_classical_surrogate_audits() if "exp2" in wanted else existing.get("exp2_classical_surrogate_audits", {})
    )
    out["exp3_regev_noise_quant_ransac"] = (
        run_exp3_regev_noise_quant_ransac() if "exp3" in wanted else existing.get("exp3_regev_noise_quant_ransac", {})
    )
    out["exp4_live_high_dim_regev"] = (
        run_exp4_live_high_dim_regev() if "exp4" in wanted else existing.get("exp4_live_high_dim_regev", {})
    )
    out["meta"]["total_elapsed_s"] = round(time.perf_counter() - t0, 2)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved benchmark results to {RESULTS_PATH} ({out['meta']['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
