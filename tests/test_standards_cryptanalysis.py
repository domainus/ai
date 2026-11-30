"""Comprehensive verification test suite for Standardized Cryptosystem Weak-Point Cryptanalysis:
  1. NIST FIPS 203 / 204 / 206 concrete RAM-constrained security margin erosion.
  2. Theorem 6 (De-Clumped Cyclic Autocorrelation) & Theorem 7 (Correlation-Free Dual-Hash
     Ring-Asymmetric MITM) on standardized sparse Ring-LWE FHE parameters (CKKS/BGV/BFV).
  3. Live end-to-end Dual-Hash Ring-Asym-MITM secret key recovery on real sparse Ring-LWE.
  4. FIPS 204 ML-DSA l_infinity-MSIS sieve-pool filtering & nonce partial-leakage security cliff.
"""

from __future__ import annotations

from research.standards_cryptanalysis.nist_pqc_ram_margins import (
    evaluate_all_nist_standards,
)
from research.standards_cryptanalysis.fhe_ring_hybrid_attack import (
    verify_theorem6_symbolic,
    evaluate_all_fhe_standards,
    experimentA_declumping_fft_mc,
    experimentB_live_ring_mitm_recovery,
)
from research.standards_cryptanalysis.mldsa_linf_msis_analysis import (
    evaluate_mldsa_linf_msis,
    evaluate_mldsa_nonce_leakage_cliff,
)
from research.standards_cryptanalysis.fhe_rep_tree_mitm import (
    verify_theorem8_representation_count_symbolic,
    evaluate_fhe_rep_tree,
    experimentC_live_rep_tree_recovery,
)
from research.standards_cryptanalysis.hqc_standard_margins import (
    evaluate_all_hqc_standards,
)


def test_nist_pqc_ram_margins_exact_and_erosion():
    data = evaluate_all_nist_standards()
    by_name = {r["name"]: r for r in data["nist_standards"]}

    # Official FIPS 203/204/206 GSA blocksize verification:
    assert 404 <= by_name["ML-KEM-512"]["beta_usvp"] <= 408
    assert 622 <= by_name["ML-KEM-768"]["beta_usvp"] <= 626
    assert 872 <= by_name["ML-KEM-1024"]["beta_usvp"] <= 876
    assert 410 <= by_name["FN-DSA-512 (Forgery)"]["beta_usvp"] <= 420

    # Verify concrete RAM-constrained erosion vs published [CL23]/[HKL18]:
    kem768_112 = [r for r in by_name["ML-KEM-768"]["ram_constrained"] if r["ram_cap_bits"] == 112][0]
    assert kem768_112["pub_sota_bits"] > 207.0
    assert kem768_112["our_sota_bits"] < 207.0  # Crosses below NIST Level 3 target!
    assert kem768_112["bits_eroded_vs_CL23_HKL18"] > 10.0

    kem1024_160 = [r for r in by_name["ML-KEM-1024"]["ram_constrained"] if r["ram_cap_bits"] == 160][0]
    assert kem1024_160["pub_sota_bits"] > 272.0
    assert kem1024_160["our_sota_bits"] < 272.0  # Crosses below NIST Level 5 target!
    assert kem1024_160["bits_eroded_vs_CL23_HKL18"] > 14.0

    dsa44_80 = [r for r in by_name["ML-DSA-44"]["ram_constrained"] if r["ram_cap_bits"] == 80][0]
    assert dsa44_80["bits_eroded_vs_CL23_HKL18"] > 9.0


def test_theorem6_and_theorem7_fhe_dual_ring_asym_mitm():
    t6 = verify_theorem6_symbolic()
    assert t6["exact_independence_residual"] == "0"

    rows = evaluate_all_fhe_standards(ram_cap_bits=None)
    assert len(rows) == 7
    for r in rows:
        # Must strictly beat BOTH standard Dual-MITM (>= 11 bits) AND Hou-Jiang CRYPTO 2026 (>= 5 bits)!
        assert r["gain_vs_std_hybrid_bits"] >= 11.0, f"Weak gain vs std on {r['name']}: {r}"
        assert r["gain_vs_hou_jiang_bits"] >= 5.0, f"Weak gain vs HJ26 on {r['name']}: {r}"
        # Strict linear-independence guard: r_hash < beta!
        assert r["our_params"]["r_hash"] < r["our_params"]["beta"]

    by_name = {r["name"]: r for r in rows}
    # Conservative HEStd-128 (N=2^15, Q=779b, h=192): drops from 129.5b uSVP / 114.0b HJ26 to < 109b!
    assert by_name["HEStd-128-15-h192"]["primal_usvp_bits"] > 128.0
    assert by_name["HEStd-128-15-h192"]["our_dual_ring_asym_mitm_bits"] < 109.0


def test_experimentA_declumping_fft_verification():
    expA = experimentA_declumping_fft_mc(seed=20261129)
    for c in expA["cases"]:
        assert c["boost_declumped_over_contiguous"] > 10.0
        assert c["rel_err_vs_indep"] < 0.05


def test_experimentB_live_ring_mitm_secret_recovery():
    expB = experimentB_live_ring_mitm_recovery(seed=20261129)
    for r in expB["live_recoveries"]:
        assert r["valid_shifts_in_instance"] >= 1
        assert r["recovered_exact_secret_slice"] is True
        assert r["recovered_shift_j"] is not None


def test_mldsa_linf_msis_and_nonce_leakage():
    msis = evaluate_mldsa_linf_msis()
    for r in msis:
        assert r["fips204_uniform_box_is_conservative"] is True
    dsa44_st = [r for r in msis if r["scheme"] == "ML-DSA-44" and "SelfTarget" in r["bound_type"]][0]
    assert dsa44_st["pool_gain_vs_single_gaussian_bits"] > 10.0

    leak = evaluate_mldsa_nonce_leakage_cliff()
    dsa44_12b = [r for r in leak if r["scheme"] == "ML-DSA-44" and r["bits_leaked_per_y_coeff"] == 12][0]
    assert dsa44_12b["sigs_for_polytime_key_recovery"] < 500
    assert dsa44_12b["after_10k_sigs_core_svp_bits"] == 0.0


def test_theorem8_rep_tree_fhe_unbounded_and_ram64():
    t8_sym = verify_theorem8_representation_count_symbolic()
    assert t8_sym["brute_force_check_k7_w3_w1_2_eps1"]["exact_match"] is True

    rows_unb = evaluate_fhe_rep_tree(ram_cap_bits=None)
    by_name = {r["name"]: r for r in rows_unb}
    for r in rows_unb:
        assert r["thm8_rep_tree_bits"] <= r["thm7_disjoint_bits"]
        assert r["gain_vs_hou_jiang_bits"] >= 6.5
        p = r["params"]
        if "r1" in p:
            assert p["r1"] + p["r2"] < p["beta"]
    # HEStd-128 drops to <= 106.5b unbounded:
    assert by_name["HEStd-128-15-h192"]["thm8_rep_tree_bits"] < 106.5

    # Under strict 2^64-bit RAM cap, HEStd-128 breaks below 120b (beating HJ26 by > 10 bits!):
    rows_64 = {r["name"]: r for r in evaluate_fhe_rep_tree(ram_cap_bits=64.0)}
    assert rows_64["HEStd-128-15-h192"]["thm8_rep_tree_bits"] < 120.0
    assert rows_64["HEStd-128-15-h192"]["gain_vs_hou_jiang_bits"] > 10.0


def test_experimentC_live_rep_tree_secret_recovery():
    expC = experimentC_live_rep_tree_recovery(n_seeds=5, base_seed=20261129)
    assert expC["valid_instances"] == 5
    assert expC["recovered_instances"] >= 3  # Exceeds (1 - 1/e)*0.5 = 31.6% theoretical lower bound
    for r in expC["runs"]:
        # Verify Level-1 compression is close to 1/B1 = 0.25:
        assert 0.15 <= r["measured_lvl1_compression"] <= 0.35


def test_theorem9_hqc_isd_doom_and_dfr_cliff():
    res = evaluate_all_hqc_standards()
    isd = {r["name"]: r for r in res["hqc_isd_unbounded_ram"]}
    isd64 = {r["name"]: r for r in res["hqc_isd_ram64"]}
    # HQC has zero RAM penalty at 2^64 bits (Dumer+DOOM uses <= 2^32 entries!):
    for name in ("HQC-128", "HQC-192", "HQC-256"):
        assert abs(isd[name]["bjmm2_doom_bits"] - isd64[name]["bjmm2_doom_bits"]) < 1e-6
        assert isd[name]["bjmm2_params"]["mem_log2"] < 34.0

    # Verify extreme DFR sensitivity cliff (>= 9 bits per +1% p* on HQC-128, >= 20 bits on HQC-256):
    dfr = {d["name"]: d for d in res["hqc_dfr_sensitivity"]}
    assert dfr["HQC-128"]["nominal"]["log2_dfr"] < -120.0
    assert dfr["HQC-128"]["dfr_bits_lost_per_1pct_error_boost"] > 9.0
    assert dfr["HQC-256"]["dfr_bits_lost_per_1pct_error_boost"] > 20.0
