"""Experiments for Coppersmith polynomial-time factoring & Regev (2023) quantum boundary."""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

from research.factoring.coppersmith import (
    choose_coppersmith_params,
    coppersmith_high_bits,
    coppersmith_hybrid_cliff,
)
from research.factoring.math_utils import generate_balanced_semiprime, verify_factorization
from research.factoring.regev_2023 import (
    generate_oracle_friendly_semiprime,
    regev_exact_quantum_sim,
    regev_oracle_factor,
    theoretical_resource_table,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def _fit_ols(xs: list[float], ys: list[float]) -> dict[str, float] | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-18:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (sse / sst) if sst > 1e-18 else 1.0
    return {"intercept": intercept, "slope": slope, "r2": r2}


def run_exp1a_coppersmith_scaling() -> dict[str, Any]:
    print("\n=== Exp 1A: Coppersmith Polynomial-Time Scaling (128->2048b, 60% of p known) ===")
    rng = random.Random(31415)
    bit_lengths = [128, 256, 512, 1024, 2048]
    rows: list[dict[str, Any]] = []
    xs_log2b: list[float] = []
    ys_log2t: list[float] = []

    for bits in bit_lengths:
        trials: list[dict[str, Any]] = []
        for idx in range(3):
            N, p, q = generate_balanced_semiprime(bits, rng)
            p_bits = p.bit_length()
            u_bits = int(p_bits * 0.40)
            p_high = (p >> u_bits) << u_bits
            res = coppersmith_high_bits(N, p_high, u_bits, m=3, t=3, centered=True)
            ok = bool(res["solved"] and res["factor"] == p and verify_factorization(N, {p: 1, q: 1}))
            if not ok:
                raise AssertionError(f"Coppersmith failed at {bits}b trial {idx}")
            trials.append({
                "idx": idx,
                "n_digits": len(str(N)),
                "unknown_bits": u_bits,
                "elapsed_ms": res["elapsed_ms"],
                "t_lll_ms": res["t_lll_ms"],
                "t_roots_ms": res["t_roots_ms"],
            })
        med_ms = statistics.median(t["elapsed_ms"] for t in trials)
        med_lll_ms = statistics.median(t["t_lll_ms"] for t in trials)
        xs_log2b.append(math.log2(bits))
        ys_log2t.append(math.log2(med_ms))
        rows.append({
            "bits": bits,
            "digits": trials[0]["n_digits"],
            "solved": len(trials),
            "total": len(trials),
            "median_ms": med_ms,
            "median_lll_ms": med_lll_ms,
            "trials": trials,
        })
        print(f"  {bits:4d}-bit ({trials[0]['n_digits']:3d}d): 3/3  med={med_ms:7.2f} ms  (LLL={med_lll_ms:6.2f} ms)")

    poly_fit = _fit_ols(xs_log2b, ys_log2t)
    if poly_fit:
        print(f"  Empirical polynomial fit: T ~ b^{poly_fit['slope']:.3f}  (R^2={poly_fit['r2']:.4f})")
    return {"rows": rows, "poly_fit_log2t_vs_log2b": poly_fit}


def run_exp1b_coppersmith_cliff() -> dict[str, Any]:
    print("\n=== Exp 1B: Coppersmith 50% Bit-Leakage Cliff (256-bit semiprimes, 5 per level) ===")
    rng = random.Random(31416)
    cases = [generate_balanced_semiprime(256, rng) for _ in range(5)]
    fracs = [0.70, 0.65, 0.60, 0.56, 0.54, 0.525, 0.51, 0.50, 0.48, 0.46]
    rows: list[dict[str, Any]] = []

    for kf in fracs:
        oneshot_solved = 0
        oneshot_times: list[float] = []
        hybrid_solved = 0
        hybrid_est_times: list[float] = []
        search_spaces: list[int] = []
        guess_bits_list: list[int] = []
        m_used = 3

        for idx, (N, p, q) in enumerate(cases):
            p_bits = p.bit_length()
            u_bits = max(1, round(p_bits * (1.0 - kf)))
            p_high = (p >> u_bits) << u_bits
            m_auto, t_auto = choose_coppersmith_params(256, max(1, u_bits - 1), max_m=7)
            m_used = m_auto
            r1 = coppersmith_high_bits(N, p_high, u_bits, m=m_auto, t=t_auto, centered=True)
            if r1["solved"]:
                assert r1["factor"] in (p, q)
                oneshot_solved += 1
            oneshot_times.append(r1["elapsed_ms"])

            rh = coppersmith_hybrid_cliff(N, p, kf, m=5, t=5, max_guesses=32, seed=900 + idx)
            if rh["solved_hybrid"]:
                assert rh["factor"] in (p, q)
                hybrid_solved += 1
            hybrid_est_times.append(rh["estimated_total_ms"])
            search_spaces.append(rh["search_space"])
            guess_bits_list.append(rh["guess_bits"])

        row = {
            "known_frac": kf,
            "known_pct": round(kf * 100.0, 1),
            "unknown_bits": round(cases[0][1].bit_length() * (1.0 - kf)),
            "oneshot_m": m_used,
            "oneshot_solved": oneshot_solved,
            "total": len(cases),
            "oneshot_median_ms": statistics.median(oneshot_times),
            "hybrid_solved_in_budget": hybrid_solved,
            "hybrid_guess_bits": int(statistics.median(guess_bits_list)),
            "hybrid_search_space": int(statistics.median(search_spaces)),
            "hybrid_est_median_ms": statistics.median(hybrid_est_times),
        }
        rows.append(row)
        print(
            f"  known={kf*100:5.1f}% (unk~{row['unknown_bits']:2d}b): "
            f"1-shot(m={m_used})={oneshot_solved}/5 ({row['oneshot_median_ms']:6.1f}ms) | "
            f"hybrid(m=5)={hybrid_solved}/5 space=2^{row['hybrid_guess_bits']} est={row['hybrid_est_median_ms']:8.1f}ms"
        )
    return {"bits": 256, "rows": rows}


def run_exp2a_regev_quantum_sim() -> dict[str, Any]:
    print("\n=== Exp 2A: Real np.fft.fftn Quantum Simulation of Regev (2023) (d=2, D=64) ===")
    targets = [(143, {11, 13}), (221, {13, 17}), (323, {17, 19}), (899, {29, 31})]
    rows: list[dict[str, Any]] = []
    spectrum_143: list[list[float]] | None = None

    for n_val, expected in targets:
        trials: list[dict[str, Any]] = []
        for s_idx, seed in enumerate((42, 43, 44)):
            want_spec = (n_val == 143 and s_idx == 0)
            res = regev_exact_quantum_sim(
                n_val, d=2, D=64, num_samples=6, seed=seed, return_spectrum=want_spec
            )
            if res["solved"]:
                assert res["factor"] in expected
            if want_spec:
                spectrum_143 = res.get("spectrum_2d")
            trials.append({
                "seed": seed,
                "solved": res["solved"],
                "factor": res["factor"],
                "t_qft_ms": res["t_qft_ms"],
                "t_lll_ms": res["t_lll_ms"],
                "valid_L_vecs": res["valid_L_vecs"],
            })
        solved_n = sum(1 for t in trials if t["solved"])
        med_qft = statistics.median(t["t_qft_ms"] for t in trials)
        med_lll = statistics.median(t["t_lll_ms"] for t in trials)
        rows.append({
            "n": n_val,
            "solved": solved_n,
            "total": len(trials),
            "median_qft_ms": med_qft,
            "median_lll_ms": med_lll,
            "median_valid_L": statistics.median(t["valid_L_vecs"] for t in trials),
            "trials": trials,
        })
        print(f"  N={n_val:3d}: {solved_n}/3 solved  qft={med_qft:5.2f}ms  lll={med_lll:5.2f}ms  valid_L={rows[-1]['median_valid_L']}")

    return {"d": 2, "D": 64, "statevector_dim": 64 * 64, "rows": rows, "spectrum_143": spectrum_143}


def run_exp2b_regev_classical_and_noise() -> dict[str, Any]:
    print("\n=== Exp 2B-1: Regev Blind Classical LLL Scaling (32–128 bits) ===")
    rng = random.Random(7070)
    bit_lengths = [32, 48, 64, 80, 96, 128]
    scaling_rows: list[dict[str, Any]] = []
    xs_log2b: list[float] = []
    ys_log2t: list[float] = []

    for bits in bit_lengths:
        trials: list[dict[str, Any]] = []
        for idx in range(3):
            N, p, q = generate_oracle_friendly_semiprime(bits, rng)
            res = regev_oracle_factor(N, p, q, sigma_mult=1.0, seed=100 + idx)
            if res["solved"]:
                assert res["factor"] in (p, q)
                assert verify_factorization(N, {res["factor"]: 1, N // res["factor"]: 1})
            trials.append({
                "idx": idx,
                "solved": res["solved"],
                "d": res["d"],
                "dim": res["dim"],
                "t_oracle_ms": res["t_oracle_ms"],
                "t_lll_ms": res["t_lll_ms"],
                "valid_L_vecs": res["valid_L_vecs"],
                "sigma": res["sigma"],
            })
        solved_n = sum(1 for t in trials if t["solved"])
        med_lll = statistics.median(t["t_lll_ms"] for t in trials)
        if solved_n >= 2:
            xs_log2b.append(math.log2(bits))
            ys_log2t.append(math.log2(med_lll))
        scaling_rows.append({
            "bits": bits,
            "unconstrained": bits <= 64,
            "d": trials[0]["d"],
            "dim": trials[0]["dim"],
            "solved": solved_n,
            "total": len(trials),
            "median_lll_ms": med_lll,
            "median_oracle_ms": statistics.median(t["t_oracle_ms"] for t in trials),
            "median_valid_L": statistics.median(t["valid_L_vecs"] for t in trials),
            "sigma": trials[0]["sigma"],
        })
        tag = "unconstrained" if bits <= 64 else "oracle-friendly"
        print(
            f"  {bits:3d}-bit ({tag:15s}, d={trials[0]['d']}, dim={trials[0]['dim']}): "
            f"{solved_n}/3  LLL={med_lll:6.2f}ms  valid_L={scaling_rows[-1]['median_valid_L']}"
        )

    regev_fit = _fit_ols(xs_log2b, ys_log2t)
    if regev_fit:
        print(f"  Regev Classical LLL scaling: T_LLL ~ b^{regev_fit['slope']:.3f}  (R^2={regev_fit['r2']:.4f})")

    print("\n=== Exp 2B-2: Regev Quantum-Noise Tolerance Cliff (48-bit, d=6, 5 trials/level) ===")
    rng_n = random.Random(8080)
    noise_cases = [generate_balanced_semiprime(48, rng_n) for _ in range(5)]
    mults = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
    noise_rows: list[dict[str, Any]] = []

    for mult in mults:
        solved_n = 0
        valid_counts: list[int] = []
        lll_times: list[float] = []
        sigma_val = 0.0
        for idx, (N, p, q) in enumerate(noise_cases):
            res = regev_oracle_factor(N, p, q, d=6, sigma_mult=mult, seed=300 + idx)
            sigma_val = res["sigma"]
            if res["solved"]:
                assert res["factor"] in (p, q)
                solved_n += 1
            valid_counts.append(res["valid_L_vecs"])
            lll_times.append(res["t_lll_ms"])
        noise_rows.append({
            "sigma_mult": mult,
            "sigma": sigma_val,
            "solved": solved_n,
            "total": len(noise_cases),
            "median_valid_L": statistics.median(valid_counts),
            "median_lll_ms": statistics.median(lll_times),
        })
        print(
            f"  mult={mult:5.1f}x (sigma={sigma_val:.2e}): "
            f"{solved_n}/5 solved  med_valid_L={noise_rows[-1]['median_valid_L']}"
        )

    return {
        "scaling_rows": scaling_rows,
        "lll_poly_fit": regev_fit,
        "noise_cliff_rows": noise_rows,
        "resource_table": theoretical_resource_table(),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    exp1a = run_exp1a_coppersmith_scaling()
    exp1b = run_exp1b_coppersmith_cliff()
    exp2a = run_exp2a_regev_quantum_sim()
    exp2b = run_exp2b_regev_classical_and_noise()

    payload = {
        "schema_version": "factoring_poly_boundary.v1",
        "exp1a_coppersmith_scaling": exp1a,
        "exp1b_coppersmith_cliff": exp1b,
        "exp2a_regev_quantum_sim": exp2a,
        "exp2b_regev_classical_and_noise": exp2b,
        "total_wall_s": time.perf_counter() - t0,
    }
    out = RESULTS_DIR / "factoring_poly_boundary.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out} in {payload['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()
