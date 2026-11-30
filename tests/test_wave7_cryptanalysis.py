"""Verification test suite for Wave 7B & 7C (Hardened Wave 8A) Cryptanalysis:
  - Theorem 19 + Live Experiment J: Post-Crites-Stewart (2025/2046) FRI/STIR/WHIR Repricing
    (including exact BCIKS20 finite-field Johnson slack & WHIR ext-field wall), RS[F_257] folding,
    and SHA-256 multi-round Fiat-Shamir grinding.
  - Theorem 20 + Live Experiment K: NIST Draft SP 800-230 (April 2026) 2^24-cap SLH-DSA exact
    0-byte sig verification & post-cap cliff, RFC 8554 / SP 800-208 LMOTS_SHA256_N32_W{1,2,4,8}
    rollback DP (exposing W8 ~37b cliff!), NISTIR 8552 exact bit/block limits, and Live GF(2^128)
    Cantor-Zassenhaus Forbidden-Attack GHASH key recovery.
"""

from __future__ import annotations

from research.standards_cryptanalysis.pcs_fri_stir_whir_repricing import (
    verify_pcs_proximity_and_fs_symbolic,
    evaluate_deployed_pcs_repricing,
    run_experiment_j_live_rs_folding_and_fs_grinding,
)
from research.standards_cryptanalysis.sp800_230_hbs_and_accordions import (
    SP800_230_PARAMS,
    evaluate_sp800_230_and_sp800_208,
    evaluate_nistir_8552_accordions,
    run_experiment_k_live_gf128_forbidden_attack,
)


def test_theorem19_pcs_repricing_bciks20_and_live_experiment_j() -> None:
    """Verify SymPy 2x Johnson query inflation, BCIKS20 finite-field commit caps, WHIR ext-field wall, and Exp J."""
    sym = verify_pcs_proximity_and_fs_symbolic()
    assert sym["all_symbolic_identities_verified"] is True
    assert sym["johnson_over_capacity_query_ratio"] == 2

    rows = {r["name"]: r for r in evaluate_deployed_pcs_repricing()}
    p3_b2 = rows["Plonky3 (BabyBear, blowup=2)"]
    assert p3_b2["conjectured_capacity_bits"] == 100.0
    assert p3_b2["provable_johnson_asymp_bits"] == 58.0
    assert p3_b2["provable_bciks20_finite_bits"] < 56.0
    assert p3_b2["deep_2026_3053_multi_ood_bits"] > 90.0
    assert p3_b2["deep_2026_3053_recovery_vs_johnson_bits"] > 30.0
    assert p3_b2["query_overhead_factor"] == 2.0

    whir = rows["WHIR-128 (Goldilocks^2, blowup=4)"]
    assert whir["target_achievable_in_current_ext_field"] is False
    assert whir["queries_needed_for_provable_johnson"] is None
    assert whir["unclipped_query_loss_cap_to_johnson_bits"] == -56.0

    exp_j = run_experiment_j_live_rs_folding_and_fs_grinding()
    j1 = exp_j["J1_rs_folding_beyond_johnson"]
    assert j1["johnson_bound"] < j1["initial_adversarial_distance"] < j1["capacity_bound"]
    assert j1["collapsed_distance_at_alpha_bad"] <= 0.30
    assert j1["median_folded_distance_across_257_alphas"] >= 0.55

    j2 = exp_j["J2_live_fiat_shamir_grinding"]
    assert j2["empirical_speedup_over_interactive"] > 3000.0


def test_theorem20_sp800_230_lms_w8_accordions_and_live_experiment_k() -> None:
    """Verify exact SP 800-230 0-byte sigs, RFC 8554 LMOTS W1/W2/W4/W8 rollback DP, NISTIR 8552 units, and Exp K."""
    for p in SP800_230_PARAMS:
        assert p.computed_sig_bytes == p.official_sig_bytes

    hbs = evaluate_sp800_230_and_sp800_208()
    by_name = {r["name"]: r for r in hbs["sp800_230_limited_slh_dsa"]}
    assert by_name["SLH-DSA-128-24"]["fors_at_2p24_bits"] >= 128.0
    assert by_name["SLH-DSA-128-24"]["fors_at_2p25_bits"] < 125.0
    assert by_name["SLH-DSA-256-24"]["post_cap_cliff_bits_per_doubling"] > 9.0

    lms = {r["rfc8554_W_bits"]: r for r in hbs["sp800_208_lms_rollback_dp"]}
    assert set(lms.keys()) == {1, 2, 4, 8}
    # Confirm RFC 8554 0b ROM multi-target loss & W8 (base 256) weakest rollback (~37b med, ~27b p10)!
    assert all(r["rom_multitarget_loss_bits"] == 0.0 for r in lms.values())
    assert lms[8]["vm_rollback_1slot_median_bits"] < 42.0
    assert lms[8]["vm_rollback_1slot_p10_bits"] < 32.0
    assert lms[4]["vm_rollback_1slot_p10_bits"] < lms[2]["vm_rollback_1slot_p10_bits"] - 10.0

    acc = {r["mode"]: r for r in evaluate_nistir_8552_accordions()}
    assert acc["HCTR2 (NISTIR 8552 Acc128 Candidate)"]["single_user_data_limit_log2_blocks"] == 41.0
    assert acc["HCTR++ / CHCTR2 (NISTIR 8552 BBBAcc)"]["single_user_data_limit_log2_blocks"] == 57.0
    assert acc["HCTR++ / CHCTR2 (NISTIR 8552 BBBAcc)"]["birthday_bound_log2_blocks"] > 80.0

    exp_k = run_experiment_k_live_gf128_forbidden_attack()
    assert exp_k["exact_128bit_H_recoveries"] == exp_k["trials"]
    assert exp_k["mean_candidate_roots_per_reuse"] <= 4.0
