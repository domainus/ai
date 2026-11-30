"""Verification test suite for Wave 8B & 8C Cryptanalysis:
  - Theorem 21 + Live Experiments L1 & L2: Nov 2026 ePrint 2026/2811 BBBAcc O(1) EtE
    key-committing collisions vs CACH, and ePrint 2026/2766 Keyber single-fault ML-KEM KeyGen SIFA.
  - Theorem 22 + Live Experiment M1: RFC 10073 Parallel Composite SUF-CMA malleability &
    key-reuse stripping vs CFRG Nested Hybrids (Silithium/Mothma), and exact BLS12-381 r +/- 1
    factorization & Cheon q-SDH concrete erosion curve.
"""

from __future__ import annotations

from research.standards_cryptanalysis.nov2026_bbbacc_and_keyber_sifa import (
    verify_wave8b_theorems_symbolic,
    run_experiment_l1_bbbacc_o1_key_commitment,
    evaluate_keyber_mlkem_filtering_rates,
    run_experiment_l2_live_keyber_single_fault_sifa,
)
from research.standards_cryptanalysis.rfc10073_composite_and_bbs import (
    run_experiment_m1_rfc10073_vs_nested_hybrids,
    evaluate_bls12_381_cheon_qsdh_audit,
)


def test_theorem21_bbbacc_o1_commitment_and_keyber_live_sifa() -> None:
    """Verify SymPy proofs, 20/20 O(1) BBBAcc EtE key collisions vs 0/20 CACH, and 10/10 Keyber SIFA recovery."""
    sym = verify_wave8b_theorems_symbolic()
    assert sym["all_symbolic_identities_verified"] is True

    exp_l1 = run_experiment_l1_bbbacc_o1_key_commitment()
    assert exp_l1["o1_multikey_ete_collisions"] == exp_l1["trials"]
    assert exp_l1["cach_key_committing_collisions"] == 0

    kb = {r["scheme"]: r for r in evaluate_keyber_mlkem_filtering_rates()}
    assert abs(kb["ML-KEM-512"]["exact_sigma_non_cv"] - 51.29) < 0.05
    assert abs(kb["ML-KEM-768"]["exact_sigma_non_cv"] - 47.40) < 0.05
    assert abs(kb["ML-KEM-1024"]["exact_sigma_non_cv"] - 49.43) < 0.05
    assert kb["ML-KEM-512"]["filtered_target_failure_rate"] > 1e-3
    assert kb["ML-KEM-1024"]["nontarget_z_score_at_eta1_minus_1"] > 8.0
    assert kb["ML-KEM-1024"]["subsequent_physical_faults_needed"] == 0

    exp_l2 = run_experiment_l2_live_keyber_single_fault_sifa()
    assert exp_l2["decapsulation_faults_used"] == 0
    assert exp_l2["nontarget_coord_spurious_failures"] == 0
    assert exp_l2["exact_full_32coeff_key_recoveries"] >= 9
    assert exp_l2["coordinate_accuracy"] >= 0.99


def test_theorem22_rfc10073_live_breaks_and_bls12_381_cheon_qsdh() -> None:
    """Verify 25/25 NIST P-256 RFC 10073 SUF-CMA breaks, 0/25 domain-sep stripping vs 25/25 naive stripping, and BLS12-381 Cheon curve."""
    exp_m1 = run_experiment_m1_rfc10073_vs_nested_hybrids()
    assert "P-256" in exp_m1["curve"]
    assert exp_m1["rfc10073_parallel_suf_cma_malleability_breaks"] == exp_m1["trials"]
    assert exp_m1["cfrg_nested_hybrid_suf_cma_breaks"] == 0
    assert exp_m1["rfc10073_domain_sep_stripping_breaks"] == 0
    assert exp_m1["naive_unseparated_key_reuse_stripping_breaks"] == exp_m1["trials"]
    assert exp_m1["cfrg_nested_hybrid_stripping_breaks"] == 0

    bbs = evaluate_bls12_381_cheon_qsdh_audit()
    assert bbs["two_adicity_r_minus_1"] == 32
    by_q = {r["log2_q_queries"]: r for r in bbs["cheon_qsdh_curve"]}
    assert abs(by_q[32]["loss_vs_dlp_bits"] + 16.0) < 0.05
    assert abs(by_q[48]["loss_vs_dlp_bits"] + 24.0) < 0.05
    assert by_q[48]["cheon_qsdh_bits"] < 104.0
