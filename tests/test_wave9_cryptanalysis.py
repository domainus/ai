"""Verification test suite for Wave 9B & 9C Cryptanalysis:
  - Theorem 23 + Live Experiments N1, N2, N3: Blind-RSA SNFS-Time Oracle Attacks (RFC 9474 /
    RFC 9578, ePrint 2026/2131), Dark Matter PQ-OPRF 2-Query Basis-Shift + F_3 ISD (ePrint 2026/2928),
    and Selective-Abort 1-Bit Blindness Oracle (ePrint 2026/2043).
  - Theorem 24 + Live Experiments O1, O2: Shamir Secret Sharing "Scale, Round, Break" over
    256-bit NIST P-256 & BLS12-381 prime fields (ePrint 2026/833), and Victor Shoup Plotkin Attacks
    on RFC 5053 R10 & RFC 6330 RaptorQ in Reconstruct-Later AVID (ePrint 2026/2338).
"""

from __future__ import annotations

from research.standards_cryptanalysis.blind_rsa_and_dark_matter_oprf import (
    verify_wave9b_theorems_symbolic,
    evaluate_blind_rsa_snfs_repricing,
    run_experiment_n1_live_blind_rsa_smooth_forgery,
    evaluate_dark_matter_oprf_isd_scaling,
    run_experiment_n2_live_dark_matter_2query_recovery,
    run_experiment_n3_selective_abort_blindness,
)
from research.standards_cryptanalysis.shamir_leakage_and_raptorq_plotkin import (
    verify_wave9c_theorems_symbolic,
    run_experiment_o1_live_scale_round_break,
    evaluate_shoup_plotkin_avid_thresholds,
    run_experiment_o2_live_plotkin_avid_break,
)


def test_theorem23_blind_rsa_dark_matter_oprf_and_selective_abort() -> None:
    """Verify SymPy proofs, Blind-RSA SNFS repricing & 20/20 forgery, Dark Matter 10/10 recovery, and Exp N3."""
    sym = verify_wave9b_theorems_symbolic()
    assert sym["all_symbolic_identities_verified"] is True
    assert abs(sym["snfs_over_gnfs_numeric"] - (0.5 ** (1.0 / 3.0))) < 1e-5

    rsa = {r["rsa_modulus_bits"]: r for r in evaluate_blind_rsa_snfs_repricing()}
    assert rsa[2048]["calibrated_gnfs_factoring_bits"] == 112.0
    assert rsa[2048]["blind_rsa_snfs_oracle_bits"] < 90.0
    assert rsa[2048]["security_margin_loss_bits"] < -20.0
    assert rsa[4096]["blind_rsa_snfs_oracle_bits"] < 128.0

    n1 = run_experiment_n1_live_blind_rsa_smooth_forgery()
    assert n1["exact_forgeries_verified"] == n1["fresh_unqueried_targets"]
    assert n1["online_blind_oracle_queries"] < 60

    dm = {r["inner_dim_m"]: r for r in evaluate_dark_matter_oprf_isd_scaling()}
    assert dm[256]["post_2026_2928_time_bits"] == 67.3
    assert dm[256]["post_2026_2928_mem_bits"] == 51.8
    assert dm[256]["meets_128b_post_2928"] is False
    assert dm[512]["meets_128b_post_2928"] is True

    n2 = run_experiment_n2_live_dark_matter_2query_recovery()
    assert n2["exact_secret_column_recoveries"] == n2["trials"]

    n3 = run_experiment_n3_selective_abort_blindness()
    assert n3["naive_distinguishing_advantage"] > 0.18
    assert n3["naive_z_score"] > 10.0
    assert n3["publicly_checkable_defense_advantage"] < 0.05


def test_theorem24_shamir_scale_round_break_and_raptorq_plotkin_attacks() -> None:
    """Verify SymPy proofs, 100% 256-bit Shamir Scale-Round-Break, Shoup Plotkin thresholds, and 25/25 Exp O2."""
    sym = verify_wave9c_theorems_symbolic()
    assert sym["all_symbolic_identities_verified"] is True
    assert sym["scale_round_break_worst_case_error_at_log2t_plus_2"] == "1/8"

    o1 = run_experiment_o1_live_scale_round_break()
    assert len(o1["configs"]) == 10
    for row in o1["configs"]:
        assert row["field_bits"] >= 255
        assert row["ind_cpa_recovery_rate"] == 1.0
        assert row["ind_cpa_max_circular_error"] <= 0.125
        assert row["uniform_256b_top2_msb_accuracy"] >= 0.90

    shoup = {r["f_byzantine"]: r for r in evaluate_shoup_plotkin_avid_thresholds()}
    assert shoup[10]["rfc5053_r10_plotkin_break_K_gt"] == 4
    assert shoup[10]["rfc6330_raptorq_plotkin_break_K_gt"] == 74
    assert shoup[333]["rfc6330_raptorq_plotkin_break_K_gt"] == 100
    assert all(r["mds_reed_solomon_vulnerable"] is False for r in shoup.values())

    o2 = run_experiment_o2_live_plotkin_avid_break()
    assert o2["fountain_lt_plotkin_breaks"] == o2["trials"]
    assert o2["mean_adversarial_subset_rank"] < o2["mds_reed_solomon_rank"]
    assert o2["mds_reed_solomon_breaks"] == 0
