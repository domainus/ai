"""Verification test suite for Wave 6 Cryptanalysis (Theorems 17-18, Experiments H-I)
and Wave 6 Adversarial Audit Remediations (ML-DSA-87 MSIS, Theorem 14 monotonicity,
SLH-DSA-256 0x200 WOTS+ carry-collapse anomaly, HQC-128 DFR target & Quantum ISD).
"""

from __future__ import annotations
import json
from pathlib import Path

from research.standards_cryptanalysis.threshold_pqc_signatures import (
    verify_threshold_mldsa_theorems_symbolic,
    evaluate_naive_partial_broadcast_collapse,
    evaluate_gaussian_renyi_smudging_cliff,
    evaluate_overflow_rejection_bias_profile,
    evaluate_threshold_fndsa_covariance_cliff,
)
from research.standards_cryptanalysis.verifiable_fhe_and_sp800_standards import (
    verify_verifiable_fhe_theorems_symbolic,
    evaluate_verifiable_fhe_soundness,
    run_experiment_i_verifiable_fhe,
    evaluate_sp800_232_ascon_margins,
    evaluate_sp800_227_hybrid_kem_combiners,
)


RESULTS = Path("results")


def test_remediation_regressions_mldsa_thm14_fips205_hqc_code_pqc() -> None:
    """Regression suite locking in all 5 adversarial audit remediations from Wave 6."""
    # 1. ML-DSA-87 l_inf-MSIS fix (removed illegal R >= q filter; restored 17.0b..20.5b sieve-pool gains)
    mldsa = json.loads((RESULTS / "mldsa_linf_msis_analysis.json").read_text())
    mldsa87_rows = [r for r in mldsa["mldsa_linf_msis_comparison"] if r["scheme"] == "ML-DSA-87"]
    assert len(mldsa87_rows) == 2
    for r in mldsa87_rows:
        assert r["fips204_uniform_box_is_conservative"] is True
        assert r["pool_gain_vs_single_gaussian_bits"] >= 15.0
    msis2x_87 = [r for r in mldsa87_rows if "2*" in r["bound_type"]][0]
    assert 265.0 < msis2x_87["gaussian_single_core_svp_bits"] < 285.0
    assert 250.0 < msis2x_87["sieve_pool_filter_core_svp_bits"] < 270.0

    # 2. Theorem 14 strict monotonicity over M_cap (decoupled M_list <= M_cap)
    thm14 = json.loads((RESULTS / "quantum_mnrs_4merge_walk.json").read_text())
    mnrs_vals = [r["T_Q_MNRS_4Merge"] for r in thm14["mnrs_4merge_geometric_barrier_frontier"]]
    asym_vals = [r["lower_bound_T_Q"] for r in thm14["asymmetric_outer_cap_nonmat_lower_bounds"]]
    assert all(mnrs_vals[i] >= mnrs_vals[i + 1] - 1e-9 for i in range(len(mnrs_vals) - 1))
    assert all(asym_vals[i] >= asym_vals[i + 1] - 1e-9 for i in range(len(asym_vals) - 1))
    assert thm14["verdict"]["beats_ECGH25_0.2846_at_M3"] is False

    # 3. FIPS 205 SLH-DSA-256 (n=32) 0x200 WOTS+ checksum carry-collapse anomaly + MAXDEPTH=2^64 FORS
    f205 = json.loads((RESULTS / "fips205_and_mlkem_dfr.json").read_text())["theorem12a_fips205_slh_dsa"]
    anom = f205["wots_0x200_carry_collapse_anomaly"]
    assert anom["level5_weaker_than_level3_under_1fault"] is True
    assert anom["slh_dsa_256_p10_bits"] < anom["slh_dsa_192_p10_bits"]
    assert anom["slh_dsa_256_expected_bits"] < anom["slh_dsa_192_expected_bits"]
    for r in f205["fips205_table"]:
        assert r["fors_at_2p64_quantum_maxdepth64_bits"] >= r["fors_at_2p64_quantum_bits"]

    # 4. HQC-128 target DFR corrected to -128
    hqc = json.loads((RESULTS / "hqc_standard_margins.json").read_text())
    hqc128 = [r for r in hqc["hqc_dfr_sensitivity"] if r["name"] == "HQC-128"][0]
    assert hqc128["target_log2_dfr"] == -128

    # 5. Code-Based PQC corrected Quantum ISD (BIKE KeyRec uses p=1 systematic check, no /64 discount)
    cpqc = json.loads((RESULTS / "code_based_pqc_head_to_head.json").read_text())
    bike1_kr = [r for r in cpqc["theorem16a_code_pqc_head_to_head"] if r["name"] == "BIKE-L1 (KeyRec)"][0]
    assert 100.0 < bike1_kr["q_prange_unbdepth_bits"] < 108.0
    assert 112.0 < bike1_kr["q_prange_maxdepth64_bits"] < 122.0


def test_theorem17_symbolic_margins_and_saved_experiment_h() -> None:
    """Verify Theorem 17 symbolic proofs, Threshold ML-DSA/FN-DSA cliffs, and live Experiment H."""
    sym = verify_threshold_mldsa_theorems_symbolic()
    assert sym["all_symbolic_identities_verified"] is True
    assert sym["safe_regime_conditional_mean"] == "0"

    naive = evaluate_naive_partial_broadcast_collapse()
    mldsa44_t8 = [r for r in naive if r["scheme"] == "ML-DSA-44" and "split_t8" in r["masking_mode"]][0]
    assert mldsa44_t8["log2_Q_star_full_s1"] < 29.0
    assert mldsa44_t8["margin_vs_nist_2p64_cap"] < -35.0

    renyi = evaluate_gaussian_renyi_smudging_cliff()
    slack16 = [r for r in renyi if r["log2_slack_over_beta"] == 16][0]
    slack28 = [r for r in renyi if r["log2_slack_over_beta"] == 28][0]
    assert slack16["log2_Q_ols_full_recovery"] < 50.0
    assert slack28["log2_Q_ols_full_recovery"] > 64.0 and slack28["min_wrapfree_log2_q_t8"] > 38.0

    ov = evaluate_overflow_rejection_bias_profile()
    ov_40 = [r for r in ov if r["beta_chk_ratio"] == 0.40][0]
    ov_100 = [r for r in ov if r["beta_chk_ratio"] == 1.00][0]
    assert ov_40["accepted_only_ols_log2_Q"] < 64.0
    assert ov_100["exact_hiding"] is True and ov_100["accepted_only_ols_log2_Q"] is None

    fndsa = evaluate_threshold_fndsa_covariance_cliff()
    f512 = {r["parties_t"]: r for r in fndsa["party_variance_split_cliff"] if r["N"] == 512}
    assert f512[1]["safe_at_2p64"] is True
    assert f512[2]["safe_at_2p64"] is False and f512[2]["log2_Q_cov_distinguish"] < 45.0
    assert f512[4]["log2_Q_cov_distinguish"] < 20.0

    # Verify saved live Experiment H (H1 phase transition + H2 active rejection 6/6 vs 0/6)
    saved = json.loads((RESULTS / "threshold_pqc_signatures.json").read_text())
    exp_h = saved["experiment_h_live_threshold_mldsa"]
    for row in exp_h["H1_unrejected_partial_ols_phase_transition"]:
        pt = row["phase_transition"]
        assert pt["0.25x"]["exact_recoveries"] <= 2
        assert pt["1.00x"]["exact_recoveries"] == 6
        assert pt["1.50x"]["exact_recoveries"] == 6
    h2 = exp_h["H2_active_rejection_overflow_bias_recovery"]
    assert h2["tight_overflow_bc1"]["exact_recoveries"] == 6
    assert h2["compliant_safe_bc8"]["exact_recoveries"] == 0
    assert h2["tight_overflow_bc1"]["mean_scaled_l2_error"] < 1.0
    assert h2["compliant_safe_bc8"]["mean_scaled_l2_error"] > 2.5


def test_theorem18_verifiable_fhe_experiment_i_and_sp800() -> None:
    """Verify Theorem 18 symbolic proof, live Experiment I, SP 800-232 Ascon, and SP 800-227 KEMs."""
    sym = verify_verifiable_fhe_theorems_symbolic()
    assert sym["uncertainty_principle_verified"] is True

    vfhe = evaluate_verifiable_fhe_soundness()
    p2_r1 = [r for r in vfhe if "t=2^16, r=1" in r["config"]][0]
    assert p2_r1["effective_soundness_bits"] == 1.0

    # Run Experiment I live (fast < 0.1s!) and verify both I1 and I2!
    exp_i = run_experiment_i_verifiable_fhe()
    bfv_p2 = exp_i["I1_bfv_composite_vs_prime_forgery"]["BFV_power_of_2_t65536"]
    bfv_pr = exp_i["I1_bfv_composite_vs_prime_forgery"]["BFV_prime_t65537"]
    assert 0.44 <= bfv_p2["one_shot_forgery_rate"] <= 0.56
    assert bfv_p2["two_shot_forgery_rate"] == 1.0
    assert bfv_pr["two_shot_forgery_rate"] <= 0.01

    for row in exp_i["I2_ckks_depth_vs_forgery_uncertainty"]:
        assert row["honest_accept_rate_at_safe_tol"] >= 0.95
        assert row["undetected_forgery_rate_at_0.5_eps_hon"] >= 0.95
        assert row["honest_accept_rate_if_tightened_to_block_shift"] <= 0.05

    ascon = evaluate_sp800_232_ascon_margins()
    reuse = [r for r in ascon if r["nonce_reused"]][0]
    assert reuse["classical_confidentiality_bits"] == 0.0
    mu32 = [r for r in ascon if r["log2_users_U"] == 32][0]
    assert mu32["classical_confidentiality_bits"] == 96.0
    assert mu32["quantum_grover_bits"] == 48.0

    kems = evaluate_sp800_227_hybrid_kem_combiners()
    by_name = {r["combiner"]: r for r in kems}
    assert by_name["IETF TLS 1.3 X25519MLKEM768 (raw concat)"]["mal_bind_k_ct"] is False
    assert by_name["Full NIST SP 800-227 KMAC Combiner"]["mal_bind_k_ct"] is True
    assert by_name["Full NIST SP 800-227 KMAC Combiner"]["mal_bind_k_pk"] is True
