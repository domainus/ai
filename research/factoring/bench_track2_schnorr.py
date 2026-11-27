"""Track 2 benchmark: RTX 5080 GPU Schnorr CVP evolution, Smoothness-Bias Paradox, & BKZ."""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from research.factoring.apex_siqs import apex_siqs_native
from research.factoring.baselines import schnorr_lattice
from research.factoring.math_utils import generate_balanced_semiprime, sieve_primes, verify_factorization
from research.factoring.schnorr_gpu_lab import (
    audit_smoothness_bias,
    evolve_schnorr_weights,
    gpu_klein_sample_schnorr,
    schnorr_v2_factor,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def run_exp2_1_gpu_evolution() -> dict[str, Any]:
    print("\n=== Exp 2.1: RTX 5080 Unconstrained Evolutionary Prime-Weight Discovery ===")
    rng = random.Random(2100)
    train_ns = [generate_balanced_semiprime(48, rng)[0] for _ in range(3)]
    evo = evolve_schnorr_weights(
        train_ns,
        d=20,
        fb_size=160,
        n_gens=14,
        pop_size=12,
        n_samples=8192,
        top_k=1024,
        use_bkz_beta=8,
        seed=2101,
    )
    print(
        f"  Evolution finished in {evo['elapsed_s']:.1f}s: baseline_fit={evo['baseline_fitness']:.5f} -> "
        f"best_fit={evo['best_fitness']:.5f} | prec={evo['learned_prec_bits']:.1f}b | "
        f"small_prime_ratios={evo['small_prime_ratios']}"
    )
    return evo


def run_exp2_2_smoothness_bias_paradox(evo: dict[str, Any]) -> dict[str, Any]:
    print("\n=== Exp 2.2: Prime-Exclusion Smoothness Paradox Audit (Held-Out Semiprimes) ===")
    specs = [
        (48, 4, 20, 120, True, 2248),
        (56, 4, 20, 180, True, 2256),
        (64, 2, 22, 260, False, 2264),
    ]
    by_bits: dict[str, Any] = {}
    for bits, n_keys, d_val, fb_sz, use_evo, seed in specs:
        rng = random.Random(seed)
        ns = [generate_balanced_semiprime(bits, rng)[0] for _ in range(n_keys)]
        ew = evo["learned_weights"] if use_evo else None
        ep = evo["learned_prec_bits"] if use_evo else None
        res = audit_smoothness_bias(
            ns,
            d=d_val,
            fb_size=fb_sz,
            n_samples=16384,
            top_k=2048,
            evolved_weights=ew,
            evolved_prec=ep,
            bkz_beta=10,
            seed=seed + 17,
        )
        by_bits[str(bits)] = res
        print(f"  [{bits}-bit, n={n_keys}, B={res['B']}, d={d_val}]")
        for m_name, m_info in res["methods"].items():
            print(
                f"    {m_name:20s}: med_b={m_info['median_r_bits']:4.1f} "
                f"sm={m_info['smooth_rate']*100:5.2f}% vs rand={m_info['random_matched_smooth_rate']*100:5.2f}% "
                f"(BIAS={m_info['smooth_bias_vs_random']:5.2f}x) | "
                f"div2/3/5/7={m_info['div2_rate']:.2f}/{m_info['div3_rate']:.2f}/{m_info['div5_rate']:.2f}/{m_info['div7_rate']:.2f}"
            )
    return by_bits


def run_exp2_3_bkz_and_end_to_end() -> dict[str, Any]:
    print("\n=== Exp 2.3A: BKZ Blocksize Sweep on Parity-Shielded 48-bit Lattice ===")
    rng = random.Random(2300)
    ns_48 = [generate_balanced_semiprime(48, rng)[0] for _ in range(2)]
    fb_48 = sieve_primes(2000)[:120]
    primes = fb_48[4:24]
    weights = [max(16, round(32.0 * __import__("math").log(p))) for p in primes]
    bkz_sweep: list[dict[str, Any]] = []
    for beta_val in [0, 6, 10, 14]:
        red_ms = []
        min_bs = []
        med_bs = []
        sm_rates = []
        spl_rates = []
        for idx, n in enumerate(ns_48):
            r = gpu_klein_sample_schnorr(
                n,
                primes,
                fb_48,
                weights,
                log_prec_bits=24.0,
                n_samples=8192,
                sigma_rel=0.45,
                use_bkz_beta=beta_val,
                bkz_tours=2,
                seed=2310 + idx,
                top_k=1024,
            )
            red_ms.append(r["reduce_ms"])
            min_bs.append(r["min_r_bits"])
            med_bs.append(r["median_r_bits"])
            sm_rates.append(r["smooth_rate"])
            spl_rates.append(r["smooth_plus_lp_rate"])
        row = {
            "beta": beta_val,
            "avg_reduce_ms": sum(red_ms) / len(red_ms),
            "avg_min_r_bits": sum(min_bs) / len(min_bs),
            "avg_median_r_bits": sum(med_bs) / len(med_bs),
            "avg_smooth_rate": sum(sm_rates) / len(sm_rates),
            "avg_smooth_plus_lp_rate": sum(spl_rates) / len(spl_rates),
        }
        bkz_sweep.append(row)
        print(
            f"  beta={beta_val:2d}: reduce={row['avg_reduce_ms']:6.1f}ms | "
            f"min_b={row['avg_min_r_bits']:4.1f} med_b={row['avg_median_r_bits']:4.1f} | "
            f"sm={row['avg_smooth_rate']*100:.2f}% spl={row['avg_smooth_plus_lp_rate']*100:.2f}%"
        )

    print("\n=== Exp 2.3B: End-to-End Factoring (Canonical Schnorr vs Parity-BKZ+GPU vs APEX-SIQS) ===")
    e2e_rows: list[dict[str, Any]] = []
    for bits in [48, 56, 64]:
        rng_b = random.Random(2400 + bits)
        cases = [generate_balanced_semiprime(bits, rng_b) for _ in range(3)]
        recs: dict[str, list[dict[str, Any]]] = {
            "canonical_schnorr": [],
            "parity_bkz_gpu": [],
            "apex_siqs_native": [],
        }
        for idx, (n, p, q) in enumerate(cases):
            # 1. Canonical Schnorr baseline
            r1 = schnorr_lattice(n, timeout_s=10.0)
            ok1 = bool(r1.solved and r1.factors and verify_factorization(n, r1.factors))
            recs["canonical_schnorr"].append(
                {
                    "solved": ok1,
                    "ms": r1.elapsed_s * 1000.0,
                    "cands": r1.stats.get("candidates_tested", 0),
                }
            )
            # 2. Parity-Shielded BKZ + RTX 5080 Klein CVP
            r2 = schnorr_v2_factor(n, mode="parity_bkz", beta=8, timeout_s=10.0, seed=500 + idx)
            ok2 = bool(
                r2["solved"] and r2["factor"] and verify_factorization(n, {r2["factor"]: 1, n // r2["factor"]: 1})
            )
            recs["parity_bkz_gpu"].append(
                {
                    "solved": ok2,
                    "ms": r2["elapsed_ms"],
                    "cands": r2["candidates_tested"],
                }
            )
            # 3. APEX-SIQS C99
            r3 = apex_siqs_native(n, timeout_s=10.0)
            ok3 = bool(r3.solved and r3.factors and verify_factorization(n, r3.factors))
            recs["apex_siqs_native"].append(
                {
                    "solved": ok3,
                    "ms": r3.elapsed_s * 1000.0,
                    "cands": 0,
                }
            )

        summary_b: dict[str, Any] = {"bits": bits, "total": 3, "methods": {}}
        for m_name, lst in recs.items():
            sol_cnt = sum(1 for x in lst if x["solved"])
            sol_ms = [x["ms"] for x in lst if x["solved"]]
            summary_b["methods"][m_name] = {
                "solved": sol_cnt,
                "total": 3,
                "solve_rate": sol_cnt / 3.0,
                "median_solved_ms": statistics.median(sol_ms) if sol_ms else None,
                "median_all_ms": statistics.median(x["ms"] for x in lst),
                "median_cands": statistics.median(x["cands"] for x in lst),
            }
        e2e_rows.append(summary_b)
        mm = summary_b["methods"]
        print(
            f"  {bits}-bit: Canon={mm['canonical_schnorr']['solved']}/3 ({mm['canonical_schnorr']['median_all_ms']:.0f}ms) | "
            f"ParityBKZ+GPU={mm['parity_bkz_gpu']['solved']}/3 ({mm['parity_bkz_gpu']['median_all_ms']:.0f}ms) | "
            f"APEX-SIQS={mm['apex_siqs_native']['solved']}/3 ({mm['apex_siqs_native']['median_all_ms']:.0f}ms)"
        )

    return {"bkz_sweep_48b": bkz_sweep, "end_to_end": e2e_rows}


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    evo = run_exp2_1_gpu_evolution()
    paradox = run_exp2_2_smoothness_bias_paradox(evo)
    e2e = run_exp2_3_bkz_and_end_to_end()
    total_s = time.perf_counter() - t0

    payload = {
        "total_runtime_s": round(total_s, 2),
        "exp2_1_gpu_evolution": evo,
        "exp2_2_smoothness_bias_paradox": paradox,
        "exp2_3_bkz_and_end_to_end": e2e,
    }
    out_path = RESULTS_DIR / "factoring_track2_schnorr.json"
    tmp_path = RESULTS_DIR / "factoring_track2_schnorr.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2))
    tmp_path.replace(out_path)
    print(f"\nSaved {out_path} in {total_s:.1f}s")


if __name__ == "__main__":
    main()
