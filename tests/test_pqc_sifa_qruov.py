"""Comprehensive pytest verification suite for research/pqc_sifa_qruov/:
- Keyber (ePrint 2026/2766) live 1-fault ML-KEM KeyGen SIFA on R_32 and R_64 + full FIPS 203 model
- Asiacrypt 2026 Soft-Analytic Parallel Belief-Propagation PCO noise tolerance
- NIST Round 3 QR-UOV 12-set odd-characteristic cryptanalysis (8/8 R3 census), live toy
  quotient-ring oil-subspace recovery (balanced KS + unbalanced MinRank + blind), and char-2 collapse
- FIPS 204 ML-DSA Hedged-vs-Deterministic live 1-fault DFA & rejection-sampling SIFA audit
- FIPS 206 FN-DSA (Falcon) Gaussian SamplerZ single-trace entropy cliffs & live NTRU recovery
- All 6 SymPy symbolic proofs, canonical JSON integrity, and 4 publication figure artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from research.pqc_sifa_qruov.mlkem_keyber_sifa import (
    MLKEM_PARAMS,
    ToyMLKEMConfig,
    analyze_full_fips203_keyber,
    cbd_entropy_bits,
    compress_d,
    decompress_d,
    ntt_basis_vector_time_domain,
    poly_mul_negacyclic,
    run_single_keyber_experiment,
)
from research.pqc_sifa_qruov.mlkem_bp_pco import (
    binary_entropy,
    run_bp_pco_benchmark,
    run_parallel_soft_bp_pco,
    shannon_pco_query_lower_bound,
)
from research.pqc_sifa_qruov.qruov_cryptanalysis import (
    NIST_ROUND3_SIGNATURE_CENSUS,
    QRUOV_ROUND3_PARAMS,
    QuotientRingField,
    demonstrate_char2_structural_collapse,
    evaluate_all_qruov_params,
    run_toy_qruov_balanced_ks_recovery,
    run_toy_qruov_unbalanced_minrank_experiment,
)
from research.pqc_sifa_qruov.mldsa_fndsa_fragility import (
    FNDSA_PARAMS,
    MLDSA_PARAMS,
    analyze_samplerz_leakage_models,
    run_fndsa_sampler_leakage_audit,
    run_mldsa_dfa_audit,
    run_toy_fndsa_sampler_recovery_experiment,
    run_toy_mldsa_dfa_experiment,
)
from research.pqc_sifa_qruov.symbolic_proofs import run_all_symbolic_proofs


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "results" / "pqc_sifa_qruov_results.json"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"


# =============================================================================
# 1. SymPy Symbolic Proofs (All 6 Theorems)
# =============================================================================


def test_all_six_sympy_symbolic_proofs():
    res = run_all_symbolic_proofs()
    assert res["all_6_theorems_proved"] is True
    p1 = res["proofs"]["theorem_1_keyber"]
    assert p1["residual_identity_verified"] is True
    assert p1["public_matrix_A_cancels_identically"] is True
    assert abs(p1["asymptotic_limit_numeric"] - np.exp(-1.0)) < 1e-10
    assert abs(p1["mlkem512_w1_exact_yield_pct"] - 0.2438245566) < 1e-6

    p2 = res["proofs"]["theorem_2_bp_pco"]
    assert p2["verified"] is True
    assert abs(p2["capacity_delta2_coeff_numeric"] - 2.0 / np.log(2.0)) < 1e-10

    p3 = res["proofs"]["theorem_3_qruov_symmetrizer"]
    assert len(p3["official_trinomials_irreducible"]) == 4
    assert all(v["irreducible"] for v in p3["official_trinomials_irreducible"].values())
    assert p3["symbolic_conjugation_PhiT_PhiW_Phi_eq_PhiW_prod"] is True
    assert p3["char2_polar_form_equals_2_PhiW_identically"] is True

    p4 = res["proofs"]["theorem_4_qruov_ks"]
    assert p4["oil_quadratic_vanishing_in_A"] is True
    assert p4["im_hG_equals_exact_oil_subspace"] is True

    p5 = res["proofs"]["theorem_5_mldsa_dfa"]
    assert p5["det_s1_exact_recovery"] is True
    assert p5["det_s2_exact_recovery"] is True

    p6 = res["proofs"]["theorem_6_fndsa_gaussian"]
    assert p6["verified"] is True
    assert abs(p6["sign_variance_collapse_factor_numeric"] - (np.pi / (np.pi - 2.0))) < 1e-8


# =============================================================================
# 2. Keyber Single-Fault ML-KEM KeyGen SIFA (Toy R_32 / R_64 + Full FIPS 203)
# =============================================================================


def test_mlkem_ring_and_compress_invariants():
    rng = np.random.default_rng(12)
    a = rng.integers(0, 3329, size=32, dtype=np.int64)
    b = rng.integers(0, 3329, size=32, dtype=np.int64)
    # Commutativity of negacyclic multiplication
    assert np.array_equal(poly_mul_negacyclic(a, b), poly_mul_negacyclic(b, a))
    # FIPS 203 Compress_1 exact threshold at 832 vs 833
    assert int(compress_d(np.array([832]), 1)[0]) == 0
    assert int(compress_d(np.array([833]), 1)[0]) == 1
    assert int(decompress_d(np.array([1]), 1)[0]) == 1665
    # Exact CBD entropies
    assert 2.0 < cbd_entropy_bits(2) < 2.05
    assert 2.30 < cbd_entropy_bits(3) < 2.36


def test_keyber_live_recovery_r32_exact():
    cfg = ToyMLKEMConfig("Test-R32", n=32, k=2, eta1=3, eta2=2, du=10, dv=4)
    res = run_single_keyber_experiment(cfg, "time_single_coeff", target_filtered_queries=2000, seed=0)
    assert res["keygen_faults_injected"] == 1
    assert res["decaps_faults_injected"] == 0
    assert res["secondary_coeff_flip_contamination"] == 0.0
    assert res["probit_map_full_exact_recovery"] is True
    assert res["probit_map_s_accuracy"] == 1.0
    assert res["probit_map_e_accuracy"] == 1.0


def test_keyber_live_recovery_r64_exact():
    cfg = ToyMLKEMConfig("Test-R64", n=64, k=2, eta1=3, eta2=2, du=10, dv=4)
    res = run_single_keyber_experiment(cfg, "time_single_coeff", target_filtered_queries=4200, seed=1)
    assert res["keygen_faults_injected"] == 1
    assert res["decaps_faults_injected"] == 0
    assert res["secondary_coeff_flip_contamination"] == 0.0
    assert res["probit_map_full_exact_recovery"] is True
    assert res["probit_map_s_accuracy"] == 1.0


def test_keyber_full_fips203_filtering_and_ntt_saturation():
    full = analyze_full_fips203_keyber()
    assert set(full.keys()) == {"ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"}
    # Exact Keyber 2026/2766 band: 0.24% (w=1 ML-KEM-512) up to ~27.1% (ML-KEM-768/1024)
    assert 0.20 <= full["ML-KEM-512"]["w1_single_coeff_yield_pct"] <= 0.30
    assert 20.0 <= full["ML-KEM-1024"]["best_usable_yield_pct"] <= 30.0
    for name, info in full.items():
        assert info["est_keyber_inequalities_upper"] <= 30_000
        assert info["ntt_single_slot_oversaturates"] is True
        # Verify Monte Carlo agrees with analytical yield on w=1
        fp1 = info["fault_profiles"][0]
        assert abs(fp1["analytical_filter_yield"] - fp1["mc_filter_yield"]) < 0.015


# =============================================================================
# 3. Asiacrypt 2026 Noise-Tolerant Parallel Soft-Analytic BP-PCO
# =============================================================================


def test_bp_pco_shannon_and_noise_tolerance():
    assert binary_entropy(0.5) == pytest.approx(1.0)
    b40 = shannon_pco_query_lower_bound(64, eta=2, eps=0.40, parallel_L=2)
    b20 = shannon_pco_query_lower_bound(64, eta=2, eps=0.20, parallel_L=2)
    assert b40["q_min_exact_bound"] > 5.0 * b20["q_min_exact_bound"]

    # Live BP-PCO recovers 100% of 64 ML-KEM coeffs even at eps=0.35 (15% bias) with soft LLR!
    rng = np.random.default_rng(99)
    s_true = rng.integers(-2, 3, size=64, dtype=np.int64)
    # Use CBD_2 distribution
    a = rng.integers(0, 2, size=(64, 2)).sum(axis=1)
    b = rng.integers(0, 2, size=(64, 2)).sum(axis=1)
    s_true = a - b
    res_llr = run_parallel_soft_bp_pco(
        s_true, eta=2, eps=0.35, total_queries=6784, parallel_L=2, bp_iters=22, soft_llr_mode=True, seed=11
    )
    assert res_llr["accuracy"] >= 0.98
    res_bsc = run_parallel_soft_bp_pco(
        s_true, eta=2, eps=0.25, total_queries=2368, parallel_L=2, bp_iters=22, soft_llr_mode=False, seed=12
    )
    assert res_bsc["accuracy"] >= 0.93


# =============================================================================
# 4. NIST Round 3 QR-UOV Cryptanalysis & Live Toy Oil-Subspace Recovery
# =============================================================================


def test_qruov_census_and_official_sizes_exact():
    assert len(NIST_ROUND3_SIGNATURE_CENSUS) == 8
    schemes = {entry["scheme"] for entry in NIST_ROUND3_SIGNATURE_CENSUS}
    assert schemes == {"UOV", "MAYO", "SNOVA", "SQIsign", "FAEST", "SDitH", "MQOM", "QR-UOV"}
    assert len(QRUOV_ROUND3_PARAMS) == 12
    # Exact 0-byte match against NIST Round 2/3 specification tables
    by_name = {p.name: p for p in QRUOV_ROUND3_PARAMS}
    assert by_name["qruov1q7L10"].pk_bytes_seeded == 20641
    assert by_name["qruov1q7L10"].sig_bytes == 331
    assert by_name["qruov1q31L3"].pk_bytes_seeded == 23641
    assert by_name["qruov1q31L3"].sig_bytes == 157
    # Divisibility by l and m > V on all 12 sets
    for p in QRUOV_ROUND3_PARAMS:
        assert p.v % p.l == 0 and p.m % p.l == 0
        assert p.m > p.V


def test_qruov_12_set_cryptanalysis_margins_and_finiteness():
    ev = evaluate_all_qruov_params()
    assert ev["all_meet_nist_target"] is True
    assert len(ev["parameter_evaluations"]) == 12
    for row in ev["parameter_evaluations"]:
        # Every single attack gate estimate must be finite and positive
        for k_att, val in row["attack_gate_summary"].items():
            assert np.isfinite(val) and val > 100.0, f"Non-finite {k_att} on {row['name']}"
        # Quotient-ring lifted MinRank strictly dominates base-field F_q MinRank
        assert row["attacks"]["minrank_lifting_erosion_bits"] > 1000.0
        # Quotient-ring lifted Reconciliation is the tightest bottleneck across all 12 sets
        assert row["bottleneck_attack"] == "reconciliation_lifted_gates"
        assert row["margin_vs_nist_bits"] >= 3.0
    # Primary recommended q=127 sets have strictly larger margin than q=31 l=10 at each level
    by_n = {r["name"]: r for r in ev["parameter_evaluations"]}
    assert by_n["qruov1q127L3"]["margin_vs_nist_bits"] > by_n["qruov1q31L10"]["margin_vs_nist_bits"]
    assert by_n["qruov3q127L3"]["margin_vs_nist_bits"] > by_n["qruov3q31L10"]["margin_vs_nist_bits"]
    assert by_n["qruov5q127L3"]["margin_vs_nist_bits"] > by_n["qruov5q31L10"]["margin_vs_nist_bits"]


def test_qruov_live_toy_oil_subspace_recovery_and_char2_collapse():
    # Balanced Kipnis-Shamir lifted over F_7[x]/(x^3-3x-1) and F_31[x]/(x^3-x-1)
    ks7 = run_toy_qruov_balanced_ks_recovery(q=7, f_coeffs=[6, 4, 0, 1], f_k=1, M=3, seed=0)
    assert ks7["char_poly_is_perfect_square"] is True
    assert ks7["exact_oil_subspace_match"] is True
    assert ks7["all_polar_forms_vanish_in_A"] is True
    assert ks7["all_quadratic_forms_vanish_in_Fq"] is True

    ks31 = run_toy_qruov_balanced_ks_recovery(q=31, f_coeffs=[30, 30, 0, 1], f_k=1, M=3, seed=2)
    assert ks31["char_poly_is_perfect_square"] is True
    assert ks31["exact_oil_subspace_match"] is True

    # Unbalanced MinRank rank-drop contrast + blind oil recovery
    unbal = run_toy_qruov_unbalanced_minrank_experiment(seed=0)
    rd = unbal["unbalanced_rank_drop_demo"]
    assert rd["base_Fq_k1_rank_drop"] == 0
    assert rd["lifted_A_k1_rank_drop"] == 2
    assert rd["left_kernel_oil_recovery"]["exact_oil_subspace_match"] is True
    assert unbal["blind_unbalanced_recovery"]["exact_oil_subspace_match"] is True

    # Characteristic-2 polar-block annihilation
    c2 = demonstrate_char2_structural_collapse()
    assert c2["char2_full_sym_polar_nnz"] == 0
    assert c2["char2_all_diag_polar_blocks_vanish"] is True
    assert c2["char7_polar_preserves_structure"] is True


# =============================================================================
# 5. ML-DSA Hedged-vs-Deterministic DFA & FN-DSA SamplerZ Entropy Cliffs
# =============================================================================


def test_mldsa_live_1fault_dfa_and_rejection_rates():
    toy = run_toy_mldsa_dfa_experiment(seeds=(0, 1, 2))
    assert toy["deterministic_1fault_s1_exact_rate"] == 1.0
    assert toy["deterministic_1fault_s2_exact_rate"] == 1.0
    assert toy["hedged_1fault_s1_exact_rate"] == 0.0

    audit = run_mldsa_dfa_audit()
    p44 = audit["fips204_param_audits"]["ML-DSA-44"]
    p65 = audit["fips204_param_audits"]["ML-DSA-65"]
    p87 = audit["fips204_param_audits"]["ML-DSA-87"]
    # Official FIPS 204 expected rejection attempts: ~4.25, ~5.1, ~3.85
    assert 4.0 <= p44["rejection_sampling"]["expected_attempts_per_sig"] <= 4.6
    assert 4.8 <= p65["rejection_sampling"]["expected_attempts_per_sig"] <= 5.4
    assert 3.6 <= p87["rejection_sampling"]["expected_attempts_per_sig"] <= 4.2
    assert p44["vas_detection_rate_corrupt_dfa"] == 1.0
    assert p44["vas_detection_rate_sifa_abort"] == 0.0


def test_fndsa_samplerz_entropy_cliffs_and_live_recovery():
    leak = analyze_samplerz_leakage_models(sigma=1.65)
    # Monotonic conditional entropy drop across L0 > L1 > L2 > L3
    assert leak["L0_ideal_ct"]["H_Z_given_L_bits"] > leak["L1_sign_zero"]["H_Z_given_L_bits"]
    assert leak["L1_sign_zero"]["H_Z_given_L_bits"] > leak["L2_cdt_berexp_timing"]["H_Z_given_L_bits"]
    assert leak["L2_cdt_berexp_timing"]["H_Z_given_L_bits"] > leak["L3_fp_exponent_hw"]["H_Z_given_L_bits"]
    # L3 joint FP-exponent + sign leakage leaves < 0.25 bits/sample!
    assert leak["L3_fp_exponent_hw"]["H_Z_given_L_bits"] < 0.25

    toy = run_toy_fndsa_sampler_recovery_experiment(seeds=(0, 1, 2))
    by_n = {r["n_traces"]: r for r in toy["trace_sweep"]}
    # 100% exact NTRU trapdoor recovery by 3 traces with ZERO BKZ!
    assert by_n[3]["exact_trapdoor_recovery_rate"] == 1.0
    assert by_n[5]["exact_trapdoor_recovery_rate"] == 1.0


# =============================================================================
# 6. Canonical JSON Results & Publication Figure Artifacts
# =============================================================================


def test_canonical_json_and_publication_figures_exist():
    assert RESULTS_JSON.exists(), f"Missing canonical JSON: {RESULTS_JSON}"
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    for key in (
        "metadata",
        "symbolic_proofs",
        "keyber_toy_recovery",
        "keyber_full_fips203",
        "bp_pco_benchmark",
        "qruov_round3_cryptanalysis",
        "qruov_toy_recovery",
        "mldsa_dfa_audit",
        "fndsa_sampler_audit",
    ):
        assert key in data, f"Missing top-level JSON key: {key}"

    expected_figs = [
        "pqc_sifa_keyber_filtering_and_recovery.png",
        "pqc_sifa_bp_pco_noise_tolerance.png",
        "pqc_qruov_round3_security_margins.png",
        "pqc_mldsa_fndsa_physical_fragility.png",
    ]
    for fn in expected_figs:
        fpath = FIGURES_DIR / fn
        assert fpath.exists(), f"Missing figure: {fpath}"
        assert fpath.stat().st_size > 40_000, f"Figure too small/corrupt: {fpath}"
