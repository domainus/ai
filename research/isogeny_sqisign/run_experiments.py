"""Deterministic CPU-only experiment runner for Post-Wesolowski SQIsign cryptanalysis.

Generates structured JSON artifacts in results/:
  - results/isogeny_sqisign_complexity.json   (Objective 1: all 6 SQIsign primes,
    Dickman vs Hildebrand-Tenenbaum, vOW vs Degree-Truncated Direct at 2^64/2^80/2^96 RAM,
    NIST MAXDEPTH=2^64 quantum Grover vs QRAM-capped Tani, and Dim-2 2026/2808 + vOW)
  - results/isogeny_sqisign_quaternion_klpt.json (Objective 2: exact O_0 axioms,
    live toy-prime Frobenius-symmetric 3D lattice verification of delta_E <= (p/2)^(1/3),
    live SigningKLPT + partial Cornacchia GCD/step-count recovery under Models L1/L2/L3,
    plus Gauss-Kuzmin asymptotic leakage scaling law).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import sympy

from .complexity import run_full_parameter_sweep
from .cornacchia_klpt import (
    _enumerate_candidates_from_bit_lengths,
    _enumerate_candidates_with_missing_quotients,
    attack_signing_klpt_from_partial_leakage,
    measure_cornacchia_leakage_entropy,
    reconstruct_xy_from_half_quotients,
    recover_secret_ideal_from_gamma,
    run_signing_klpt,
)
from .quaternion import (
    o0_gram_matrix_2x,
    sample_random_left_o0_ideal,
    shortest_frobenius_conjugate_degree,
)
from .smoothness import (
    amortized_tree_step_cost,
    dickman_rho,
    exact_dp_smooth_counts,
    ht_isogeny_tree_size,
    ht_psi_smooth,
    ht_sqrt_smooth_sum,
)


def compute_gauss_kuzmin_scaling() -> Dict[str, float]:
    """Exact Gauss-Kuzmin theoretical entropy and conditional bit-length leakage scaling.

    Under Gauss-Kuzmin, Pr[q = k] = log2(1 + 1/(k*(k+2))) for k >= 1.
    Computes:
    - H(q): Shannon entropy per Euclidean quotient (bits)
    - H(b): bits leaked per step by observing b = floor(log2(q))
    - H(q | b) = H(q) - H(b): remaining bits per step given bit-length b
    - Levy's constant: average half-palindrome steps per bit of M'
      s / log2(M') = 6 * (ln 2)^2 / pi^2 ~ 0.292107
    - Remaining search entropy per bit of M' under Model L1 (bit-lengths only):
      (s / log2(M')) * H(q | b)
    """
    # Sum up to k = 50000 (tail < 1e-4 bits)
    ks = np.arange(1, 50001, dtype=np.float64)
    probs = np.log2(1.0 + 1.0 / (ks * (ks + 2.0)))
    probs /= np.sum(probs)
    H_q = float(-np.sum(probs * np.log2(probs)))

    # Group by bit-length b = floor(log2(k))
    b_vals = np.floor(np.log2(ks)).astype(int)
    max_b = int(b_vals[-1])
    b_probs = np.bincount(b_vals, weights=probs, minlength=max_b + 1)
    nz = b_probs > 0
    H_b = float(-np.sum(b_probs[nz] * np.log2(b_probs[nz])))
    H_q_given_b = H_q - H_b

    # Group by (bit-length b, LSB parity q & 1) for binary-GCD leakage Model L1+
    bp_keys = 2 * b_vals + (ks.astype(int) & 1)
    bp_probs = np.bincount(bp_keys, weights=probs, minlength=2 * (max_b + 1))
    nz_bp = bp_probs > 0
    H_bp = float(-np.sum(bp_probs[nz_bp] * np.log2(bp_probs[nz_bp])))
    H_q_given_bp = H_q - H_bp

    # Levy's constant: each continued-fraction step grows denominator by exp(pi^2/(12 ln 2))
    # For half-palindrome of M' = P_h^2 + P_{h-1}^2 ~ 2 * P_h^2, log2(P_h) ~ 0.5 * log2(M'),
    # so s ~ (0.5 * log2(M')) / (pi^2 / (12 * (ln 2)^2)) = (6 * (ln 2)^2 / pi^2) * log2(M')!
    steps_per_bit_M = 6.0 * (math.log(2.0) ** 2) / (math.pi ** 2)
    bits_per_step_M = 1.0 / steps_per_bit_M
    rem_bits_per_bit_M = steps_per_bit_M * H_q_given_b
    rem_bits_per_bit_M_bp = steps_per_bit_M * H_q_given_bp

    return {
        "gauss_kuzmin_H_q_bits": H_q,
        "gauss_kuzmin_H_b_bits": H_b,
        "gauss_kuzmin_H_q_given_b_bits": H_q_given_b,
        "gauss_kuzmin_H_q_given_b_and_lsb_bits": H_q_given_bp,
        "fraction_step_entropy_leaked_by_bitlen": H_b / H_q,
        "fraction_step_entropy_leaked_by_bitlen_and_lsb": H_bp / H_q,
        "levy_half_steps_per_bit_M": steps_per_bit_M,
        "levy_bits_M_per_step": bits_per_step_M,
        "remaining_search_bits_per_bit_M_L1": rem_bits_per_bit_M,
        "remaining_search_bits_per_bit_M_L1_plus_lsb": rem_bits_per_bit_M_bp,
        "projected_L1_search_bits_p324_3_M332": rem_bits_per_bit_M * 332.0,
        "projected_L1_search_bits_p500_27_M512": rem_bits_per_bit_M * 512.0,
        "projected_L1_search_bits_p664_17_M676": rem_bits_per_bit_M * 676.0,
        "projected_L1_plus_lsb_search_bits_p324_3_M332": rem_bits_per_bit_M_bp * 332.0,
        "projected_L1_plus_lsb_search_bits_p500_27_M512": rem_bits_per_bit_M_bp * 512.0,
        "projected_L1_plus_lsb_search_bits_p664_17_M676": rem_bits_per_bit_M_bp * 676.0,
    }


def run_smoothness_validation() -> List[Dict]:
    """Validate Dickman rho(u) and Hildebrand-Tenenbaum saddle-point vs exact DP."""
    cases = [(10**5, 31), (10**6, 53), (10**6, 101), (10**7, 37), (10**7, 101)]
    rows = []
    for N, B in cases:
        dp = exact_dp_smooth_counts(N, B)
        lnN = math.log(N)
        u = lnN / math.log(B)
        ht_psi = math.exp(ht_psi_smooth(lnN, B).log_value)
        dick_psi = N * dickman_rho(u)
        ht_S = math.exp(ht_isogeny_tree_size(lnN, B).log_value)
        ht_H = math.exp(ht_sqrt_smooth_sum(lnN, B).log_value)
        cost = amortized_tree_step_cost(lnN, B)
        rows.append(
            {
                "N": N,
                "B": B,
                "u": round(u, 4),
                "exact_psi": dp["psi_count"],
                "ht_psi": round(ht_psi, 2),
                "ht_psi_ratio": round(ht_psi / dp["psi_count"], 4),
                "dickman_psi": round(dick_psi, 2),
                "dickman_psi_ratio": round(dick_psi / dp["psi_count"], 4),
                "exact_S": dp["tree_size"],
                "ht_S": round(ht_S, 2),
                "ht_S_ratio": round(ht_S / dp["tree_size"], 4),
                "exact_H_half": round(dp["sqrt_sum"], 2),
                "ht_H_half": round(ht_H, 2),
                "ht_H_half_ratio": round(ht_H / dp["sqrt_sum"], 4),
                "exact_dec_muls": round(dp["dec_order_avg_muls"], 3),
                "ht_dec_muls": round(cost["decreasing_order_muls"], 3),
                "exact_inc_muls": round(dp["inc_order_avg_muls"], 3),
                "ht_inc_muls": round(cost["increasing_order_muls"], 3),
                "vow_chain_muls": round(cost["vow_full_chain_muls"], 3),
            }
        )
    return rows


def run_quaternion_and_klpt_experiments(seed: int = 2026) -> Dict:
    """Run Objective 2 live quaternion + Frobenius lattice + Cornacchia/KLPT experiments."""
    rng = np.random.default_rng(seed)

    # 1. Empirical Frobenius-symmetric 3D lattice & delta_E <= (p/2)^(1/3) verification
    frob_rows = []
    for p in [251, 1019, 4099, 10007, 32771]:
        det_o0 = int(sympy.Matrix(o0_gram_matrix_2x(p)).det())
        deltas = []
        all_det_p_over_4 = True
        smooth_7 = 0
        smooth_19 = 0
        n_samples = 40
        ell_list = [int(sympy.nextprime(int(p * 1.2 + k * 24))) for k in range(n_samples)]
        for ell in ell_list:
            I = sample_random_left_o0_ideal(p, ell, rng)
            dE, det3, _ = shortest_frobenius_conjugate_degree(I)
            deltas.append(dE)
            if det3.numerator * 4 != p * det3.denominator:
                all_det_p_over_4 = False
            factors = sympy.factorint(dE) if dE > 1 else {}
            max_fac = max(factors.keys()) if factors else 1
            if max_fac <= 7:
                smooth_7 += 1
            if max_fac <= 19:
                smooth_19 += 1

        bound = (p / 2.0) ** (1.0 / 3.0)
        frob_rows.append(
            {
                "p": p,
                "det_G_O0_equals_p2": det_o0 == p * p,
                "n_curves": n_samples,
                "all_det_G3_equals_p_over_4": all_det_p_over_4,
                "minkowski_bound_p_over_2_cbrt": round(bound, 4),
                "max_delta_E": int(max(deltas)),
                "median_delta_E": float(np.median(deltas)),
                "mean_delta_E": round(float(np.mean(deltas)), 3),
                "all_satisfy_bound": all(d <= bound + 1e-9 for d in deltas),
                "frac_7_smooth": round(smooth_7 / n_samples, 3),
                "frac_19_smooth": round(smooth_19 / n_samples, 3),
            }
        )

    # 2. Live SigningKLPT + Partial Cornacchia GCD/Step-Count Secret-Ideal Recovery
    klpt_trials = []
    toy_configs = [
        (251, 37, 8),
        (1019, 103, 8),
        (4099, 211, 8),
        (10007, 331, 8),
        (65519, 503, 8),
        (262147, 751, 8),
        (1048583, 1009, 8),
    ]
    for p, nj_hint, slack in toy_configs:
        N_J = int(sympy.nextprime(nj_hint))
        J = sample_random_left_o0_ideal(p, N_J, rng)
        inst = run_signing_klpt(p, J, rng, e0_slack_bits=slack, e1_slack_bits=8)
        tr = inst.rep_int_result.trace
        rx, ry, rM, rr0 = reconstruct_xy_from_half_quotients(tr.full_half_quotients)
        brillhart_ok = (rx, ry, rM, rr0) == (tr.x, tr.y, tr.M_prime, tr.r0)

        direct_ideals = recover_secret_ideal_from_gamma(
            inst.public_response_ideal_K, inst.gamma, inst.e0, inst.e1
        )
        zt_rad = max(20, abs(inst.rep_int_result.z) + 4, abs(inst.rep_int_result.t) + 4)

        t0 = time.perf_counter()
        xy_L1 = _enumerate_candidates_from_bit_lengths(
            tr.bit_lengths_loop, q_final_max=max(8, tr.q_final + 2), max_candidates=250000
        )
        rep_L1 = attack_signing_klpt_from_partial_leakage(
            inst, xy_L1, "L1_step_and_bitlengths", zt_radius=zt_rad
        )
        dt_L1 = time.perf_counter() - t0

        miss = [0, tr.step_count_s - 1] if tr.step_count_s >= 2 else [0]
        t1 = time.perf_counter()
        xy_L2 = _enumerate_candidates_with_missing_quotients(
            tr.quotients_loop,
            miss,
            q_max_missing=max(12, max(tr.quotients_loop) + 1),
            q_final_max=max(8, tr.q_final + 2),
            max_candidates=250000,
        )
        rep_L2 = attack_signing_klpt_from_partial_leakage(
            inst, xy_L2, "L2_missing_2_quotients", zt_radius=zt_rad
        )
        dt_L2 = time.perf_counter() - t1

        klpt_trials.append(
            {
                "p": p,
                "p_bits": p.bit_length(),
                "N_J": N_J,
                "e0": inst.e0,
                "e1": inst.e1,
                "M_prime": tr.M_prime,
                "M_prime_bits": tr.M_prime.bit_length(),
                "step_count_s": tr.step_count_s,
                "q_final": tr.q_final,
                "quotients_loop": list(tr.quotients_loop),
                "bit_lengths_loop": list(tr.bit_lengths_loop),
                "brillhart_palindromic_exact": brillhart_ok,
                "direct_gamma_candidates": len(direct_ideals),
                "direct_gamma_exact_J": J in direct_ideals,
                "L1": {
                    "raw_xy": rep_L1.raw_xy_candidates,
                    "mod_survivors": rep_L1.mod_filter_survivors,
                    "integ_survivors": rep_L1.integrality_survivors,
                    "recovered_ideals": rep_L1.recovered_ideals_count,
                    "exact_secret_recovered": rep_L1.exact_secret_recovered,
                    "wall_s": round(dt_L1, 4),
                },
                "L2": {
                    "missing_indices": miss,
                    "raw_xy": rep_L2.raw_xy_candidates,
                    "mod_survivors": rep_L2.mod_filter_survivors,
                    "integ_survivors": rep_L2.integrality_survivors,
                    "recovered_ideals": rep_L2.recovered_ideals_count,
                    "exact_secret_recovered": rep_L2.exact_secret_recovered,
                    "wall_s": round(dt_L2, 4),
                },
            }
        )

    # 3. Multi-trial statistical recovery rate on p=10007 (20 independent random secret keys)
    n_multi = 20
    multi_p = 10007
    l1_hits = 0
    l2_hits = 0
    direct_hits = 0
    l1_raw_counts = []
    l1_integ_counts = []
    for k in range(n_multi):
        nj = int(sympy.nextprime(200 + 37 * k))
        J = sample_random_left_o0_ideal(multi_p, nj, rng)
        inst = run_signing_klpt(multi_p, J, rng, e0_slack_bits=8, e1_slack_bits=8)
        tr = inst.rep_int_result.trace
        if J in recover_secret_ideal_from_gamma(
            inst.public_response_ideal_K, inst.gamma, inst.e0, inst.e1
        ):
            direct_hits += 1
        zt_rad = max(20, abs(inst.rep_int_result.z) + 4, abs(inst.rep_int_result.t) + 4)
        xy_L1 = _enumerate_candidates_from_bit_lengths(
            tr.bit_lengths_loop, q_final_max=max(8, tr.q_final + 2), max_candidates=250000
        )
        rep_L1 = attack_signing_klpt_from_partial_leakage(inst, xy_L1, "L1", zt_radius=zt_rad)
        l1_raw_counts.append(rep_L1.raw_xy_candidates)
        l1_integ_counts.append(rep_L1.integrality_survivors)
        if rep_L1.exact_secret_recovered:
            l1_hits += 1
        miss = [0, tr.step_count_s - 1] if tr.step_count_s >= 2 else [0]
        xy_L2 = _enumerate_candidates_with_missing_quotients(
            tr.quotients_loop,
            miss,
            q_max_missing=max(12, max(tr.quotients_loop) + 1),
            q_final_max=max(8, tr.q_final + 2),
            max_candidates=250000,
        )
        rep_L2 = attack_signing_klpt_from_partial_leakage(inst, xy_L2, "L2", zt_radius=zt_rad)
        if rep_L2.exact_secret_recovered:
            l2_hits += 1

    # 4. Model L3: Information-theoretic leakage across bit widths
    entropy_rows = [
        measure_cornacchia_leakage_entropy(M_bits=mb, n_primes=1500, seed=1337 + mb)
        for mb in [16, 20, 24]
    ]

    return {
        "seed": seed,
        "frobenius_3d_lattice_verification": frob_rows,
        "klpt_scaling_trials": klpt_trials,
        "multi_key_benchmark": {
            "p": multi_p,
            "n_keys": n_multi,
            "direct_gamma_recovery_rate": direct_hits / n_multi,
            "L1_bitlength_recovery_rate": l1_hits / n_multi,
            "L2_missing2_recovery_rate": l2_hits / n_multi,
            "L1_median_raw_xy": float(np.median(l1_raw_counts)),
            "L1_median_integ_survivors": float(np.median(l1_integ_counts)),
        },
        "entropy_leakage_L3": entropy_rows,
        "gauss_kuzmin_asymptotic_scaling": compute_gauss_kuzmin_scaling(),
    }


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("[1/3] Running smoothness validation (Exact DP vs HT vs Dickman)...")
    smooth_val = run_smoothness_validation()

    print("[2/3] Running full 6-prime post-Wesolowski complexity sweep...")
    comp_sweep = run_full_parameter_sweep()

    comp_out = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "smoothness_dp_validation": smooth_val,
        "parameter_sweep": comp_sweep,
    }
    comp_path = results_dir / "isogeny_sqisign_complexity.json"
    comp_path.write_text(json.dumps(comp_out, indent=2) + "\n")
    print(f"  -> Wrote {comp_path} ({time.perf_counter() - t0:.2f}s elapsed)")

    t1 = time.perf_counter()
    print("[3/3] Running live quaternion + Cornacchia/KLPT secret-ideal recovery experiments...")
    klpt_out = run_quaternion_and_klpt_experiments(seed=2026)
    klpt_out["generated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    klpt_path = results_dir / "isogeny_sqisign_quaternion_klpt.json"
    klpt_path.write_text(json.dumps(klpt_out, indent=2) + "\n")
    print(f"  -> Wrote {klpt_path} ({time.perf_counter() - t1:.2f}s elapsed)")


if __name__ == "__main__":
    main()
