"""Comprehensive Pytest Verification Suite for Symmetric Accordions, Rijndael-256,
Key-Committing Attacks (ePrint 2026/2811 vs CACH), RFC 10032 AEGIS-128L/256,
and Q1 vs Q2 Quantum Simon Cryptanalysis (ePrint 2026/1001).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from research.symmetric_accordions.security_margins import (
    MODE_SPECS,
    bits_to_blocks_log2,
    blocks_to_bits_log2,
    sprp_or_aead_advantage,
    solve_max_log2_blocks_for_advantage,
    evaluate_all_security_margins,
)
from research.symmetric_accordions.key_commitment_lab import (
    aes128_encrypt_block,
    aes128_decrypt_block,
    polyval_bytes,
    ghash_bytes,
    ghash_mulX_bytes,
    hctr2_encrypt,
    hctr2_decrypt,
    chctr2_encrypt,
    chctr2_decrypt,
    ete_chctr2_encrypt,
    ete_chctr2_decrypt,
    hctr_plus_encrypt,
    hctr_plus_decrypt,
    cach_chctr2_encrypt,
    cach_chctr2_decrypt,
    verify_rfc8452_polyval_ghash_isomorphism,
    run_invisible_salamanders_gcm_demo,
    run_forbidden_attack_ghash_and_polyval,
    attack_ete_chctr2_o1,
    attack_ete_hctr_plus_o1,
    audit_hctr_pp_v1_vs_v2_invertibility,
    benchmark_cach_birthday_scaling,
)
from research.symmetric_accordions.rijndael256_audit import (
    rijndael256_encrypt,
    rijndael256_decrypt,
    exact_min_active_sboxes_milp,
    byte_diffusion_profile,
    find_impossible_differentials,
    run_live_integral_distinguisher,
    sok_2026_1035_margin_catalog,
    _AES128_SHIFTS,
    _RIJNDAEL256_SHIFTS,
)
from research.symmetric_accordions.quantum_simon_sim import (
    gf2_rref_and_kernel,
    run_exact_fwht_statevector_suite,
    run_fullwidth_128bit_q2_attacks,
    simulate_distributed_simon_2026_1001,
    build_q1_vs_q2_security_matrix,
)
from research.symmetric_accordions.adversarial_audit import (
    verify_symbolic_proofs,
    run_full_adversarial_audit,
)


# =============================================================================
# 1. Security Margins & Exact Bit-vs-Block Unit Accounting Tests
# =============================================================================

def test_exact_bit_vs_block_conversions():
    # NISTIR 8552 Acc128: 2^48 bits == 2^41 128-bit blocks
    assert bits_to_blocks_log2(48.0, 128) == pytest.approx(41.0)
    # NISTIR 8552 BBBAcc: 2^64 bits == 2^57 128-bit blocks
    assert bits_to_blocks_log2(64.0, 128) == pytest.approx(57.0)
    # Acc256: 2^104 bits == 2^96 256-bit blocks
    assert bits_to_blocks_log2(104.0, 256) == pytest.approx(96.0)
    assert blocks_to_bits_log2(41.0, 128) == pytest.approx(48.0)


def test_hctr2_exact_crowley_bound_and_bit_vs_block_inflation():
    hctr2 = next(s for s in MODE_SPECS if s.mode_id == "hctr2_acc128")
    adv_41 = sprp_or_aead_advantage(hctr2, 41.0)
    adv_48 = sprp_or_aead_advantage(hctr2, 48.0)
    ratio = float(adv_48 / adv_41)
    assert abs(ratio - 16384.0) < 1.0  # Exact 2^14 = 16,384x quadratic inflation
    assert -46.0 < float(math.log2(float(adv_41))) < -45.0
    # Advantage inversion consistency check
    max_blk = solve_max_log2_blocks_for_advantage(hctr2, -32.0)
    adv_check = sprp_or_aead_advantage(hctr2, max_blk)
    assert abs(float(math.log2(float(adv_check))) - (-32.0)) < 1e-4


def test_rfc10032_aegis_tag_key_commitment_and_random_nonce():
    res = evaluate_all_security_margins()
    by_id = {m["mode_id"]: m for m in res["modes"]}
    # 128-bit tag caps key-commitment at 64b even for AEGIS-256!
    assert by_id["aegis_128l_t128"]["key_commit_cmt4_bits"] == 64.0
    assert by_id["aegis_128l_t256"]["key_commit_cmt4_bits"] == 128.0
    assert by_id["aegis_256_t128"]["key_commit_cmt4_bits"] == 64.0
    assert by_id["aegis_256_t256"]["key_commit_cmt4_bits"] == 128.0
    # Multi-user u=2^32 drops 128-bit keys to 96b, keeps 256-bit keys at 224b
    assert by_id["aegis_128l_t256"]["multi_user"]["u_2e32"]["effective_key_bits"] == 96.0
    assert by_id["aegis_256_t256"]["multi_user"]["u_2e32"]["effective_key_bits"] == 224.0
    # Random nonce limit at 2^-32: AEGIS-256 >> AEGIS-128L >> AES-GCM
    gcm_rnd = by_id["aes256_gcm"]["normalized_limits"]["eps_2e-32"]["random_nonce_max_log2_blocks"]
    a128_rnd = by_id["aegis_128l_t256"]["normalized_limits"]["eps_2e-32"]["random_nonce_max_log2_blocks"]
    a256_rnd = by_id["aegis_256_t256"]["normalized_limits"]["eps_2e-32"]["random_nonce_max_log2_blocks"]
    assert a256_rnd > a128_rnd > gcm_rnd


def test_accordion_hierarchy_monotonicity():
    res = evaluate_all_security_margins()
    by_id = {m["mode_id"]: m for m in res["modes"]}
    # At Adv=2^-32, Acc256 > BBBAcc-3n/4 > CHCTR2/HCTR++ (2n/3) > HCTR2 (Acc128)
    b_hctr2 = by_id["hctr2_acc128"]["normalized_limits"]["eps_2e-32"]["max_log2_bits"]
    b_chctr2 = by_id["chctr2_ete"]["normalized_limits"]["eps_2e-32"]["max_log2_bits"]
    b_3n4 = by_id["bbbacc_3n4"]["normalized_limits"]["eps_2e-32"]["max_log2_bits"]
    b_acc256 = by_id["acc256_rijndael256"]["normalized_limits"]["eps_2e-32"]["max_log2_bits"]
    assert b_acc256 > b_3n4 > b_chctr2 > b_hctr2


# =============================================================================
# 2. Exact AES-128, GF(2^128) POLYVAL/GHASH, & Key-Commitment Lab Tests
# =============================================================================

def test_fips197_aes128_and_rfc8452_polyval_ghash_isomorphism():
    iso = verify_rfc8452_polyval_ghash_isomorphism(n_trials=30, seed=101)
    assert iso["fips197_aes128_verified"] is True
    assert iso["rfc8452_appendix_a_polyval_verified"] is True
    assert iso["rfc8452_isomorphism_mismatches"] == 0


def test_hctr2_chctr2_hctr_plus_cach_roundtrip():
    rng = np.random.default_rng(77)
    k1 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
    k2 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
    h1 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
    h2 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
    tw = [bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist()) for _ in range(2)]
    m0 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
    tail = [bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist()) for _ in range(3)]

    u, v = hctr2_encrypt(k1, tw, m0, tail)
    assert hctr2_decrypt(k1, tw, u, v) == (m0, tail)

    u2, v2 = chctr2_encrypt(k1, k2, tw, m0, tail)
    assert chctr2_decrypt(k1, k2, tw, u2, v2) == (m0, tail)

    u3, v3 = hctr_plus_encrypt(k1, k2, h1, h2, tw, m0, tail)
    assert hctr_plus_decrypt(k1, k2, h1, h2, tw, u3, v3) == (m0, tail)

    uc, vc, tag = cach_chctr2_encrypt(k1, k2, tw, [m0, *tail], tag_bits=256)
    ok, dec = cach_chctr2_decrypt(k1, k2, tw, uc, vc, tag, tag_bits=256)
    assert ok and dec == [m0, *tail]
    # Tampering 1 bit in tag must reject
    bad_tag = bytes([tag[0] ^ 1]) + tag[1:]
    ok_bad, _ = cach_chctr2_decrypt(k1, k2, tw, uc, vc, bad_tag, tag_bits=256)
    assert not ok_bad


def test_live_o1_ete_chctr2_collision_and_cach_rejection():
    rng = np.random.default_rng(1234)
    for _ in range(5):
        k1 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
        k2 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
        if k1 == k2:
            k2 = bytes([k2[0] ^ 1]) + k2[1:]
        mm1 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
        mm2 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
        t1 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
        t2 = bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist())
        res = attack_ete_chctr2_o1(k1, k2, mm1, mm2, t1, t2)
        assert res["valid_under_K1_K2"] and res["valid_under_K2_K1"]
        assert res["identical_ciphertext"] and res["distinct_keys"]
        # CACH-CHCTR2 must reject swapped key
        msg = [bytes.fromhex(h) for h in res["decrypted_msg"]]
        tw1 = [bytes.fromhex(h) for h in res["tweak_orig"]]
        tw2 = [bytes.fromhex(h) for h in res["tweak_prime"]]
        u_c, v_c, tag_c = cach_chctr2_encrypt(k1, k2, tw1, msg, tag_bits=256)
        ok_swap, _ = cach_chctr2_decrypt(k2, k1, tw2, u_c, v_c, tag_c, tag_bits=256)
        assert not ok_swap


def test_live_o1_ete_hctr_plus_same_tweak_collision():
    rng = np.random.default_rng(5678)
    for _ in range(5):
        args = [bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist()) for _ in range(8)]
        res = attack_ete_hctr_plus_o1(args[0], args[1], args[2], args[3], args[4], args[5], [args[6]], args[7])
        assert all(res.values())


def test_invisible_salamanders_and_dual_forbidden_attack():
    sal = run_invisible_salamanders_gcm_demo(n_trials=5, seed=99)
    assert sal["verified"] is True
    forb = run_forbidden_attack_ghash_and_polyval(n_trials=3, n_blocks=4, seed=99)
    assert forb["ghash"]["verified"] is True
    assert forb["polyval"]["verified"] is True


def test_hctr_pp_khairallah_inversion_audit():
    res = audit_hctr_pp_v1_vs_v2_invertibility(n_trials=10, seed=42)
    assert res["v1_buggy_rekey_roundtrip_passes"] == 0
    assert res["v2_fixed_rekey_roundtrip_passes"] == 10
    assert res["khairallah_2026_591_bug_reproduced"] is True


def test_cach_birthday_scaling():
    res = benchmark_cach_birthday_scaling(seed=2026)
    assert res["verified"] is True
    assert 0.42 <= res["fitted_log2_slope_vs_tau"] <= 0.58


# =============================================================================
# 3. Exact Rijndael-256 Cryptanalysis & Margin Audit Tests
# =============================================================================

def test_rijndael256_14r_roundtrip():
    rng = np.random.default_rng(2026)
    for _ in range(15):
        k = bytes(rng.integers(0, 256, 32, dtype=np.uint8).tolist())
        pt = bytes(rng.integers(0, 256, 32, dtype=np.uint8).tolist())
        ct = rijndael256_encrypt(k, pt, n_rounds=14, omit_last_mc=True)
        assert rijndael256_decrypt(k, ct, n_rounds=14, omit_last_mc=True) == pt
        assert ct != pt


def test_rijndael256_exact_milp_min_active_sboxes():
    expected_aes = {1: 1, 2: 5, 3: 9, 4: 25, 5: 26, 6: 30}
    expected_r256 = {1: 1, 2: 5, 3: 9, 4: 25, 5: 41, 6: 50}
    for r in range(1, 7):
        assert exact_min_active_sboxes_milp(4, _AES128_SHIFTS, r) == expected_aes[r]
        assert exact_min_active_sboxes_milp(8, _RIJNDAEL256_SHIFTS, r) == expected_r256[r]


def test_rijndael256_diffusion_and_6r_impossible_differential():
    d_aes = byte_diffusion_profile(4, _AES128_SHIFTS, max_rounds=4)
    d_r256 = byte_diffusion_profile(8, _RIJNDAEL256_SHIFTS, max_rounds=4)
    assert next(d["round"] for d in d_aes if d["active_bytes"] == 16) == 2
    assert next(d["round"] for d in d_r256 if d["active_bytes"] == 32) == 3

    assert find_impossible_differentials(4, _AES128_SHIFTS, 4)["total_single_byte_impossible_pairs"] == 256
    assert find_impossible_differentials(4, _AES128_SHIFTS, 5)["exists"] is False
    assert find_impossible_differentials(8, _RIJNDAEL256_SHIFTS, 6)["total_single_byte_impossible_pairs"] == 1024
    assert find_impossible_differentials(8, _RIJNDAEL256_SHIFTS, 7)["exists"] is False


def test_rijndael256_live_4r_integral_distinguisher():
    integ = run_live_integral_distinguisher(n_keys=3, seed=2026)
    r256_int = integ["rijndael256_integral"]
    aes_int = integ["aes128_integral"]
    # Rijndael-256 holds through Round 4 (8 exact all-distinct A bytes!) and breaks at Round 5
    assert r256_int[2]["all_bytes_zero_xor_holds"] is True
    assert r256_int[3]["distinguisher_holds"] is True
    assert r256_int[3]["min_all_distinct_A_bytes_across_keys"] == 8
    assert r256_int[4]["distinguisher_holds"] is False
    # AES-128 holds through Round 3 and breaks at Round 4
    assert aes_int[2]["all_bytes_zero_xor_holds"] is True
    assert aes_int[3]["distinguisher_holds"] is False


# =============================================================================
# 4. Live Q2 Simon (FWHT Statevector + 128b Real Modes) & Distributed Simon Tests
# =============================================================================

def test_gf2_rref_and_kernel_exact():
    # Known 5-bit period s = 0b10110 (22): generate 4 linearly independent vectors orthogonal to s
    s = 0b10110
    vecs = [v for v in range(1, 32) if ((v & s).bit_count() & 1) == 0]
    rank, ker = gf2_rref_and_kernel(vecs[:10], 5)
    assert rank == 4 and ker == [s]


def test_exact_fwht_statevector_simon_all_four_modes():
    fwht = run_exact_fwht_statevector_suite(seed=2026)
    assert fwht["all_verified"] is True
    assert fwht["cbc_mac_9q"]["exact_match"] is True
    assert fwht["pmac_8q"]["recovered_secret_L"] is True
    assert fwht["gcm_9q"]["exact_match"] is True
    assert fwht["hctr2_9q"]["exact_match"] is True


def test_fullwidth_128bit_q2_simon_all_four_modes():
    f128 = run_fullwidth_128bit_q2_attacks(n_trials=3, seed=2026)
    assert f128["cbc_mac_aes128"]["verified"] is True
    assert f128["pmac_aes128"]["verified"] is True
    assert f128["gcm_aes128"]["verified"] is True
    assert f128["hctr2_aes128_polyval"]["verified"] is True
    assert 125.0 <= f128["gcm_aes128"]["mean_q2_queries"] <= 145.0
    assert 250.0 <= f128["hctr2_aes128_polyval"]["mean_total_q2_queries"] <= 280.0


def test_distributed_simon_2026_1001_and_q1_acc256():
    dist = simulate_distributed_simon_2026_1001(n_bits=128, seed=2026)
    assert dist["all_verified"] is True
    q_by_k = {p["num_nodes_k"]: p["input_qubits_per_node"] for p in dist["partitions"]}
    assert q_by_k == {1: 128, 2: 65, 4: 33, 8: 17}

    mat = {r["mode"]: r for r in build_q1_vs_q2_security_matrix()}
    assert mat["Acc256 (HCTR2[Rijndael-256])"]["q1_offline_simon_log2_time"] == 128.0
    assert mat["Acc256 (HCTR2[Rijndael-256])"]["q1_maxdepth64_key_log2"] == 192.0


# =============================================================================
# 5. SymPy Symbolic Proofs, 8 Adversarial Audits, Canonical JSON & Figures Tests
# =============================================================================

def test_all_5_sympy_symbolic_proofs():
    proofs = verify_symbolic_proofs()
    assert len(proofs) == 5
    assert all(p["verified"] for p in proofs.values())


def test_canonical_json_and_figures_artifacts_present_and_valid():
    json_files = [
        "results/symmetric_accordions_margins.json",
        "results/symmetric_accordions_key_commitment.json",
        "results/symmetric_accordions_rijndael256.json",
        "results/symmetric_accordions_quantum_simon.json",
        "results/symmetric_accordions_audit.json",
    ]
    for jf in json_files:
        p = Path(jf)
        assert p.exists(), f"Missing canonical JSON artifact: {jf}"
        data = json.loads(p.read_text())
        assert isinstance(data, dict) and len(data) > 0

    audit = json.loads(Path("results/symmetric_accordions_audit.json").read_text())
    assert audit["summary"]["all_passed"] is True
    assert audit["summary"]["proofs_passed"] == 5
    assert audit["summary"]["audits_passed"] == 8

    fig_files = [
        "reports/figures/fig1_accordion_sprp_bit_vs_block_margins.png",
        "reports/figures/fig2_key_commitment_ete_vs_cach.png",
        "reports/figures/fig3_rijndael256_cryptanalysis_margins.png",
        "reports/figures/fig4_quantum_q1_vs_q2_simon.png",
    ]
    for ff in fig_files:
        p = Path(ff)
        assert p.exists() and p.stat().st_size > 20_000, f"Missing or tiny figure: {ff}"

    report = Path("reports/symmetric_accordions_q2_cryptanalysis.md")
    assert report.exists() and report.stat().st_size > 10_000
