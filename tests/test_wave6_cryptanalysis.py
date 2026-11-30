"""Verification test suite for Wave 6 / Wave 7A Hardened Cryptanalysis (Theorems 17-18,
Experiments H1-H3 & I1-I3, Live RFC 7748 X25519 Bit-255 IND-CCA Break) and Wave 6/7A
Adversarial Audit Remediations.
"""

from __future__ import annotations
import json
from pathlib import Path

from research.standards_cryptanalysis.threshold_pqc_signatures import (
    verify_threshold_mldsa_theorems_symbolic,
    evaluate_naive_partial_broadcast_collapse,
    evaluate_gaussian_renyi_smudging_cliff,
    evaluate_overflow_rejection_bias_profile,
    run_experiment_h_live_threshold_mldsa,
    evaluate_threshold_fndsa_covariance_cliff,
)
from research.standards_cryptanalysis.verifiable_fhe_and_sp800_standards import (
    verify_verifiable_fhe_theorems_symbolic,
    evaluate_verifiable_fhe_soundness,
    run_experiment_i_verifiable_fhe,
    evaluate_sp800_232_ascon_margins,
    run_live_x25519_bit255_ind_cca_break,
    evaluate_sp800_227_hybrid_kem_combiners,
)


RESULTS = Path("results")


def test_remediation_regressions_mldsa_thm14_fips205_hqc_code_pqc() -> None:
    """Regression suite locking in all 5 Wave 6 adversarial audit remediations."""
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


def test_theorem17_hardened_boundary_strip_negacyclic_and_live_experiment_h() -> None:
    """Verify hardened Theorem 17 symbolic proofs, Boundary-Strip breaking bc=50% below 2^64,
    non-zero beta_chk=58/78 reporting, negacyclic Falcon inverse, and LIVE Experiment H (H1/H2/H3).
    """
    sym = verify_threshold_mldsa_theorems_symbolic()
    assert sym["all_symbolic_identities_verified"] is True
    assert sym["negacyclic_falcon_1_minus_X_times_P_mod_XN_plus_1"] == 2

    naive = evaluate_naive_partial_broadcast_collapse()
    mldsa44_t8 = [r for r in naive if r["scheme"] == "ML-DSA-44" and "split_t8" in r["masking_mode"]][0]
    assert mldsa44_t8["log2_Q_star_full_s1"] < 29.0

    renyi = evaluate_gaussian_renyi_smudging_cliff()
    cr = renyi["exact_2p64_crossings"]
    assert 31.0 < cr["ols_2p64_log2_sigma_y"] < 32.0
    assert 37.0 < cr["ols_2p64_log2_q_min_128b"] < 38.5
    assert 45.0 < cr["kl_known_s_2p64_log2_q_min_128b"] < 47.0

    ov = evaluate_overflow_rejection_bias_profile()
    z_rows = {r["beta_chk_ratio"]: r for r in ov["z_channel_gamma1_131072"]}
    # Boundary-Strip breaks beta_chk=50% BELOW 2^64 even though raw OLS is 2^70.93!
    assert z_rows[0.50]["accepted_only_ols_log2_Q"] > 64.0
    assert z_rows[0.50]["boundary_strip_log2_Q"] < 62.0
    assert z_rows[0.50]["optimal_strip_log2_Q"] < 59.0
    # beta_chk=75% (58/78) must accurately report finite OLS (not inf/None) and exact_hiding=False!
    assert z_rows[0.75]["exact_hiding"] is False
    assert z_rows[0.75]["accepted_only_ols_log2_Q"] is not None
    assert z_rows[1.00]["exact_hiding"] is True and z_rows[1.00]["accepted_only_ols_log2_Q"] is None

    # LowBits s2 channel (insider/known-t0, gamma2=95232) & split-t4 channel are strictly tighter than z channel (gamma1=131072)
    s2_rows = {r["beta_chk_ratio"]: r for r in ov["lowbits_s2_insider_known_t0_gamma2_95232"]}
    t4_rows = {r["beta_chk_ratio"]: r for r in ov["z_channel_split_t4_gamma1_32768"]}
    assert s2_rows[0.50]["optimal_strip_log2_Q"] < z_rows[0.50]["optimal_strip_log2_Q"]
    assert t4_rows[0.50]["optimal_strip_log2_Q"] < z_rows[0.50]["optimal_strip_log2_Q"] - 1.5

    fndsa = evaluate_threshold_fndsa_covariance_cliff()
    f512 = {r["parties_t"]: r for r in fndsa["party_variance_split_cliff"] if r["N"] == 512}
    assert f512[1]["kl_safe_at_2p64"] is True
    assert f512[2]["kl_safe_at_2p64"] is False and f512[2]["uncond_cov_safe_at_2p64"] is True
    assert f512[3]["uncond_cov_safe_at_2p64"] is False
    # Exact Falcon full-trapdoor recovery formula (2*b + 22.36): b=24 must be > 64 (2^70.36)!
    trunc_by_b = {r["precision_bits_b"]: r for r in fndsa["mpc_fixed_point_truncation_cliff"]}
    assert trunc_by_b[24]["negacyclic_floor_full_trapdoor_log2_Q"] > 69.0
    assert trunc_by_b[24]["floor_full_trapdoor_safe_at_2p64"] is True

    # Run Experiment H LIVE (fast vectorized twisted FFT: < 2s on CPU!)
    exp_h = run_experiment_h_live_threshold_mldsa()
    for row in exp_h["H1_unrejected_partial_ols_phase_transition"]:
        pt = row["phase_transition"]
        assert pt["0.25x"]["exact_recoveries"] <= 2
        assert pt["1.00x"]["exact_recoveries"] >= 5
        assert pt["1.50x"]["exact_recoveries"] == 6
    h2 = exp_h["H2_active_rejection_strip_vs_ols"]
    assert h2["tight_overflow_bc1"]["empirical_variance_reduction_ratio"] > 2.0
    assert h2["tight_overflow_bc1"]["boundary_strip_exact_recoveries"] >= h2["tight_overflow_bc1"]["naive_ols_exact_recoveries"]
    assert h2["compliant_safe_bc8"]["boundary_strip_exact_recoveries"] == 0
    assert h2["compliant_safe_bc8"]["naive_ols_exact_recoveries"] == 0
    assert exp_h["H3_negacyclic_falcon_floor_recovery"]["full_2N_trapdoor_sum_recovered"] is True


def test_theorem18_hardened_unit_key_oracle_sp800_and_x25519_break() -> None:
    """Verify hardened Theorem 18: unit-key r=128 0b BFV break, CKKS oracle 32-bit key extraction,
    corrected SP 800-232 (2026/3076 & cls_forg <= cls_conf), and live 1-query X25519 bit-255 IND-CCA break.
    """
    sym = verify_verifiable_fhe_theorems_symbolic()
    assert sym["all_symbolic_identities_verified"] is True

    vfhe = evaluate_verifiable_fhe_soundness()
    unit_r128 = [r for r in vfhe if "Unit-Key" in r["config"]][0]
    assert unit_r128["effective_soundness_bits"] == 0.0

    exp_i = run_experiment_i_verifiable_fhe()
    assert exp_i["I1_bfv_forgery"]["BFV_power_of_2_unit_key_r128"]["one_shot_all_128_tags_forgery_rate"] == 1.0
    assert exp_i["I1_bfv_forgery"]["BFV_poly_ring_unit_R_2p16_N32"]["one_shot_ring_unit_forgery_rate"] == 1.0
    assert exp_i["I1_bfv_forgery"]["BFV_prime_65537_r1"]["two_shot_forgery_rate"] <= 0.01
    for row in exp_i["I2_ckks_rms_linf_tail_slack"]:
        assert row["honest_accept_rate_at_6sigma_tol"] >= 0.98
        assert row["undetected_forgery_rate_at_3sigma_shift"] >= 0.95
        assert row["honest_accept_rate_at_0.9sigma_tight"] <= 0.05
    i3 = exp_i["I3_ckks_real_noise_midpoint_oracle_key_recovery"]
    assert i3["exact_integer_key_recoveries"] == i3["trials"]
    assert i3["max_relative_error"] < 1e-6
    assert i3["avg_oracle_queries_per_key"] < 550.0

    ascon = evaluate_sp800_232_ascon_margins()
    for r in ascon:
        if not r["nonce_reused"]:
            assert r["classical_forgery_bits"] <= r["classical_confidentiality_bits"]
            assert r["quantum_maxdepth64_dw_bits"] > r["quantum_grover_query_bits"]
    nom = [r for r in ascon if r["log2_users_U"] == 0 and not r["nonce_reused"]][0]
    mu48 = [r for r in ascon if r["log2_users_U"] == 48][0]
    assert nom["quantum_maxdepth64_dw_bits"] == 78.8
    assert abs(mu48["quantum_non_qram_gate_bits"] - 88.0) < 0.2
    reuse = [r for r in ascon if r["nonce_reused"]][0]
    assert reuse["classical_confidentiality_bits"] == 0.0
    assert reuse["classical_forgery_bits"] == 96.0
    assert reuse["quantum_grover_query_bits"] == 64.0

    brk = run_live_x25519_bit255_ind_cca_break()
    assert brk["rfc7748_test_vector_verified"] is True
    assert brk["sha3_concat_hash_1query_ind_cca_break_rate"] == 1.0
    assert brk["raw_concat_1query_ind_cca_break_rate"] == 1.0

    kems = {r["combiner"]: r for r in evaluate_sp800_227_hybrid_kem_combiners()}
    assert kems["Naive Concat-Hash SHA3-256(ss_MLKEM768 || ss_X25519)"]["ind_cca_hybrid_standalone"] is False
    assert kems["IETF TLS 1.3 X25519MLKEM768 (raw concat)"]["ind_cca_hybrid_standalone"] is False
    assert kems["Full NIST SP 800-227 KMAC256 Combiner"]["classical_ind_cca_bits"] == 176.2
    assert kems["Full NIST SP 800-227 KMAC256 Combiner"]["post_shor_quantum_ind_cca_bits"] == 128.0
