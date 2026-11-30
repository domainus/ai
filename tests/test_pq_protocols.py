"""Comprehensive pytest suite for Post-Quantum Protocol & Composite Standard Cryptanalysis.

Covers all 4 pillars, exact cryptographic primitives, live CPU PoCs, defenses,
6 SymPy symbolic proofs, 7 adversarial self-audits, and canonical artifacts.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pytest

from research.pq_protocols.adversarial_audit import (
    run_adversarial_self_audits,
    run_sympy_symbolic_proofs,
)
from research.pq_protocols.composite_signatures import (
    ED_L,
    P256_G,
    P256_N,
    dual_suf_hybrid_sign,
    dual_suf_hybrid_verify,
    ecdsa_p256_malleate,
    ecdsa_p256_sign,
    ecdsa_p256_verify,
    ed25519_keygen,
    ed25519_sign,
    ed25519_verify,
    mldsa_keygen,
    mldsa_sign,
    mldsa_verify,
    mothma_sign,
    mothma_verify,
    p256_is_on_curve,
    p256_keygen,
    p256_mul,
    run_composite_signature_pocs,
    silithium_sign,
    silithium_verify,
)
from research.pq_protocols.hpke_pq_malbind import (
    aes128_gcm_decrypt,
    aes128_gcm_encrypt,
    forge_two_recipient_aes_gcm_collision,
    hpke_key_schedule_base,
    mlkem768_decaps_internal,
    mlkem768_encaps_internal,
    mlkem768_keygen_internal,
    run_hpke_pq_malbind_pocs,
    verify_nist_aes128_gcm_vector,
    x25519,
    X25519_BASE,
)
from research.pq_protocols.mls_treekem_etk import (
    TreeKEMState,
    copath,
    direct_path,
    root,
    run_mls_euf_vs_suf_group_split_poc,
    simulate_etk_pcs_healing_window,
    simulate_pq_mls_blanking_bandwidth,
    verify_etk_vs_etk_psk_healing,
)
from research.pq_protocols.spqr_simulator import (
    GF2_16,
    MLKEM768_CT_BYTES,
    MLKEM768_EK_BYTES,
    SPQR_DEFAULT_CHUNK_BYTES,
    SystematicCauchyRS,
    simulate_adversarial_reorder_buffer_stall,
    simulate_asymmetric_turn_chat,
    simulate_spqr_epoch_symmetric,
    verify_gf16_erasure_codec_on_mlkem768,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# Pillar 1: Signal SPQR Triple Ratchet Tests
# =============================================================================

def test_gf16_primitive_and_field_axioms():
    assert GF2_16.verify_primitive()
    rng = random.Random(101)
    for _ in range(50):
        a = rng.randrange(1, 65536)
        b = rng.randrange(1, 65536)
        assert GF2_16.mul(a, GF2_16.inv(a)) == 1
        assert GF2_16.mul(GF2_16.div(a, b), b) == a


def test_cauchy_rs_mlkem768_ek_ct_recovery_and_pure_parity():
    res = verify_gf16_erasure_codec_on_mlkem768(seed=42)
    assert res["gf16_primitive_verified"] is True
    assert res["k_ek"] == 29
    assert res["k_ct"] == 26
    assert res["k_total_epoch"] == 55
    assert res["ek_exact_recovery"] is True
    assert res["ct_exact_recovery"] is True

    # Pure parity subset (zero systematic chunks) must reconstruct identically
    payload = hashlib.shake_256(b"pure-parity-ek").digest(MLKEM768_EK_BYTES)
    codec = SystematicCauchyRS(payload, SPQR_DEFAULT_CHUNK_BYTES)
    parity_only = [codec.emit_chunk(codec.k + i) for i in range(codec.k)]
    assert SystematicCauchyRS.decode(parity_only, codec.k, MLKEM768_EK_BYTES, SPQR_DEFAULT_CHUNK_BYTES) == payload


def test_spqr_negative_binomial_matches_theory():
    rng = np.random.default_rng(777)
    aligned = simulate_spqr_epoch_symmetric(29, 26, 0.25, 4000, rng, mid_epoch_compromise=False)
    mid = simulate_spqr_epoch_symmetric(29, 26, 0.25, 4000, rng, mid_epoch_compromise=True)
    assert aligned["rel_err_vs_theory"] < 0.02
    assert mid["rel_err_vs_theory"] < 0.02
    # Mid-epoch compromise mean must exceed aligned mean by ~1.49x
    assert 1.44 < (mid["mean"] / aligned["mean"]) < 1.54


def test_spqr_asymmetry_targeted_drop_and_adaptive_hardening():
    rng = np.random.default_rng(888)
    honest_10_1 = simulate_asymmetric_turn_chat(29, 26, 10, 1, 0.0, 0.0, 200, rng)
    assert honest_10_1["mean_exposed_msgs"] == pytest.approx(308.0, abs=1e-6)

    unif_8 = simulate_asymmetric_turn_chat(29, 26, 10, 1, 0.08, 0.08, 300, rng)
    # 8% global drop budget concentrated on Bob -> p_bob = 0.08 * 11 / 1 = 0.88
    targ_8 = simulate_asymmetric_turn_chat(29, 26, 10, 1, 0.0, 0.88, 300, rng, max_turns=600)
    assert targ_8["mean_exposed_msgs"] / unif_8["mean_exposed_msgs"] > 5.5

    # Hardening: adaptive 256B minority chunking reduces k_ct from 26 to 5
    hard_p0 = simulate_asymmetric_turn_chat(29, 5, 10, 1, 0.0, 0.0, 100, rng)
    assert honest_10_1["mean_exposed_msgs"] / hard_p0["mean_exposed_msgs"] == pytest.approx(4.0, abs=1e-6)


def test_spqr_reorder_bounded_vs_unbounded():
    rng = np.random.default_rng(999)
    res = simulate_adversarial_reorder_buffer_stall(29, 26, 36, 0.5, 60, 150, rng, max_msgs=1200)
    assert res["amplification_bounded_vs_unbounded"] > 1.3


# =============================================================================
# Pillar 2: PQ-MLS / RFC 9420 TreeKEM & ETK (2025/229) Tests
# =============================================================================

def test_rfc9420_lbbt_indexing_and_blank_resolution():
    assert root(8) == 7
    assert direct_path(0, 8) == [1, 3, 7]
    assert copath(0, 8) == [2, 5, 11]

    tree = TreeKEMState(8)
    # Full tree: each copath node resolves to itself (total 3 ciphertexts)
    assert tree.total_copath_ciphertexts(0) == 3
    # Remove leaf 2 -> blanks leaf 2 and its direct path [5, 3, 7]
    tree.apply_remove(2)
    # Copath node 5 is now blank -> resolves to its right leaf (leaf 3, node 6)
    assert tree.resolution(5) == [6]
    # Add an unmerged leaf at blank slot 2 -> adds leaf 2 to unmerged_leaves of populated ancestors
    added = tree.apply_external_add_proposal(reuse_blank=True)
    assert added == 2
    assert tree.resolution(5) == [4, 6]


def test_etk_without_psk_vs_etk_psk_healing():
    proof = verify_etk_vs_etk_psk_healing()
    assert proof["etk_without_psk_all_5_external_epochs_compromised"] is True
    assert proof["etk_psk_epoch1_healed_immediately"] is True
    assert proof["etk_psk_epoch2_external_remains_healed_because_external_secret_reset"] is True
    assert proof["etk_psk_caveat_epoch3_internal_commit_still_re_taints_via_unhealed_leaf0"] is True


def test_etk_steady_and_growing_phase_transition():
    rng = np.random.default_rng(1234)
    steady = simulate_etk_pcs_healing_window(24, 1, 0.25, False, 400, rng)
    grow = simulate_etk_pcs_healing_window(24, 1, 0.25, True, 400, rng)
    assert abs(steady["mean_full_heal_epochs"] - 32.0) / 32.0 < 0.15
    assert abs(grow["mean_full_heal_epochs"] - 48.0) / 48.0 < 0.15
    assert grow["mean_full_heal_epochs"] > steady["mean_full_heal_epochs"] * 1.25


def test_pq_mls_bandwidth_explosion_under_blanking():
    rows = simulate_pq_mls_blanking_bandwidth([64, 256], churn_ops=120, f_ext_list=[0.0, 0.75], seed=55)
    n256_f0 = [r for r in rows if r["n_members"] == 256 and r["f_ext"] == 0.0][0]
    n256_f75 = [r for r in rows if r["n_members"] == 256 and r["f_ext"] == 0.75][0]
    assert n256_f75["resolution_blowup_vs_log2"] > 2.0
    assert n256_f75["pq_mlkem_vs_x25519_ratio"] > 30.0
    assert (
        n256_f75["commit_bytes"]["X-Wing / MLKEM768-X25519 (Hybrid PQ-MLS)"]["mean_commit_bytes"]
        > n256_f0["commit_bytes"]["X-Wing / MLKEM768-X25519 (Hybrid PQ-MLS)"]["mean_commit_bytes"] * 1.8
    )


def test_mls_euf_vs_suf_group_split_live():
    poc = run_mls_euf_vs_suf_group_split_poc(seed=321)
    assert poc["ecdsa_p256_fips186_5"]["group_split_succeeded"] is True
    assert poc["ecdsa_p256_fips186_5"]["proposal_ref_diverged"] is True
    assert poc["rfc10073_mldsa_ecdsa_classical"]["group_split_succeeded"] is True
    assert poc["rfc10073_mldsa_ed25519_post_shor"]["group_split_succeeded"] is True
    assert poc["strict_ed25519_classical"]["group_split_blocked"] is True
    assert poc["cfrg_mothma_defense"]["group_split_blocked"] is True
    assert poc["cfrg_silithium_defense"]["group_split_blocked"] is True
    assert poc["dual_suf_hybrid_defense"]["group_split_blocked"] is True


# =============================================================================
# Pillar 3: RFC 10073 vs CFRG Mothma / Silithium / Dual-SUF-Hybrid Tests
# =============================================================================

def test_p256_ed25519_mldsa_primitives_roundtrip():
    assert p256_is_on_curve(P256_G)
    assert p256_mul(P256_N, P256_G) is None

    sk_ec, pk_ec = p256_keygen(seed=b"test-ec")
    msg = b"roundtrip-test-msg"
    sig_ec = ecdsa_p256_sign(sk_ec, msg, low_s=True)
    assert ecdsa_p256_verify(pk_ec, msg, sig_ec, enforce_low_s=True)
    assert not ecdsa_p256_verify(pk_ec, msg + b"!", sig_ec, enforce_low_s=False)
    mal_ec = ecdsa_p256_malleate(sig_ec)
    assert ecdsa_p256_verify(pk_ec, msg, mal_ec, enforce_low_s=False)
    assert not ecdsa_p256_verify(pk_ec, msg, mal_ec, enforce_low_s=True)

    ed_seed, _, pk_ed = ed25519_keygen(seed=b"E" * 32)
    sig_ed = ed25519_sign(ed_seed, msg)
    assert ed25519_verify(pk_ed, msg, sig_ed, strict_s=True)
    assert not ed25519_verify(pk_ed, msg + b"!", sig_ed, strict_s=True)
    # Non-canonical S + L rejected in strict RFC 8032 mode
    s_val = int.from_bytes(sig_ed[32:], "little")
    sig_ed_bad = sig_ed[:32] + (s_val + ED_L).to_bytes(32, "little")
    assert not ed25519_verify(pk_ed, msg, sig_ed_bad, strict_s=True)

    pk_pq, sk_pq = mldsa_keygen(seed=b"M" * 32)
    sig_pq = mldsa_sign(sk_pq, msg)
    assert mldsa_verify(pk_pq, msg, sig_pq)
    assert not mldsa_verify(pk_pq, msg + b"!", sig_pq)


def test_composite_signatures_full_poc_suite():
    res = run_composite_signature_pocs(trials=6, seed=20260403)
    assert res["poc3a_classical_ecdsa_malleability"]["rfc10073_fips186_5_malleated_accepted"] == 6
    assert res["poc3a_classical_ecdsa_malleability"]["mothma_malleated_rejected"] == 6
    assert res["poc3a_classical_ecdsa_malleability"]["silithium_neg_s_rejected"] == 6

    assert res["poc3b_post_shor_quantum_suf_break"]["rfc10073_low_s_ecdsa_forged"] == 6
    assert res["poc3b_post_shor_quantum_suf_break"]["rfc10073_ed25519_forged"] == 6
    assert res["poc3b_post_shor_quantum_suf_break"]["mothma_rejected"] == 6
    assert res["poc3b_post_shor_quantum_suf_break"]["silithium_rejected"] == 6
    assert res["poc3b_post_shor_quantum_suf_break"]["dual_suf_hybrid_rejected"] == 6

    assert res["poc3c_key_reuse_component_stripping"]["naive_parallel_raw_msg_stripped"] == 6
    assert res["poc3c_key_reuse_component_stripping"]["rfc10073_raw_msg_strip_blocked"] == 6
    assert res["poc3c_key_reuse_component_stripping"]["rfc10073_mprime_strip_succeeded"] == 6
    assert res["poc3c_key_reuse_component_stripping"]["mothma_strip_blocked"] == 6
    assert res["poc3c_key_reuse_component_stripping"]["silithium_strip_blocked"] == 6

    assert res["poc3d_adversarial_pq_broken_suf_audit"]["mothma_outer_resign_forged"] == 6
    assert res["poc3d_adversarial_pq_broken_suf_audit"]["silithium_msis_live_forgery_demo"]["silithium_msis_forgery_valid"] is True
    assert res["poc3d_adversarial_pq_broken_suf_audit"]["silithium_msis_live_forgery_demo"]["dual_suf_rejects_same_msis"] is True
    assert res["poc3d_adversarial_pq_broken_suf_audit"]["dual_suf_hybrid_pq_resign_rejected"] == 6


# =============================================================================
# Pillar 4: draft-ietf-hpke-pq & FIPS 203 ML-KEM-768 MAL-BIND Tests
# =============================================================================

def test_fips203_mlkem768_and_x25519_roundtrip():
    ek, dk = mlkem768_keygen_internal(b"\x11" * 32, b"\x22" * 32)
    assert len(ek) == MLKEM768_EK_BYTES == 1184
    assert len(dk) == 2400
    K_enc, ct = mlkem768_encaps_internal(ek, b"\x33" * 32)
    assert len(ct) == MLKEM768_CT_BYTES == 1088
    assert len(K_enc) == 32
    K_dec, matched = mlkem768_decaps_internal(dk, ct)
    assert matched is True
    assert K_dec == K_enc
    # Flip 1 bit of ciphertext -> implicit rejection
    ct_bad = bytes([ct[0] ^ 1]) + ct[1:]
    K_bad, matched_bad = mlkem768_decaps_internal(dk, ct_bad)
    assert matched_bad is False
    assert K_bad != K_enc

    # X25519 DH commutativity
    sk_a, sk_b = b"\x44" * 32, b"\x55" * 32
    pk_a, pk_b = x25519(sk_a, X25519_BASE), x25519(sk_b, X25519_BASE)
    assert x25519(sk_a, pk_b) == x25519(sk_b, pk_a)


def test_hpke_pq_malbind_and_salamanders_full_suite():
    assert verify_nist_aes128_gcm_vector()
    res = run_hpke_pq_malbind_pocs(seed=20260404)

    p4a = res["poc4a_mlkem768_expanded_key_h_injection"]
    assert p4a["breaks_MAL_BIND_K_PK_and_K_CT_simultaneously"] is True
    assert p4a["seed_based_decaps_blocks_h_injection"] is True

    p4b = res["poc4b_mlkem768_implicit_reject_z_reuse"]
    assert p4b["fips203_implicit_reject_collision_K1_eq_K2"] is True
    assert p4b["hardened_J_with_H_ek_blocks_collision"] is True

    p4c = res["poc4c_xwing_expanded_boundary_propagation"]
    assert p4c["xwing_expanded_key_collision_propagates_to_hpke_aead_key"] is True
    assert p4c["full_transcript_combiner_blocks_propagation"] is True

    p4d = res["poc4d_multi_recipient_hpke_aes_gcm_collision"]
    assert p4d["nist_sp800_38d_tc2_verified"] is True
    assert p4d["recipient1_gcm_verify_passed"] is True
    assert p4d["recipient2_gcm_verify_passed"] is True
    assert p4d["multi_recipient_plaintexts_diverged"] is True
    assert p4d["recipient1_plaintext_block0"] == "APPROVE_PAY_9999"
    assert p4d["recipient2_plaintext_block1"] == "REJECT__PAY_0000"
    assert p4d["key_committing_hpke_blocks_collision"] is True


# =============================================================================
# SymPy Proofs, Adversarial Self-Audits & Canonical Artifacts Tests
# =============================================================================

def test_all_6_sympy_symbolic_proofs_verified():
    res = run_sympy_symbolic_proofs()
    assert res["all_sympy_proofs_verified"] is True
    assert res["count_verified"] == 6
    assert res["count_total"] == 6


def test_all_7_adversarial_self_audits_passed():
    res = run_adversarial_self_audits(seed=20260405)
    assert res["all_audits_passed"] is True
    assert res["count_passed"] == 7
    assert res["count_total"] == 7


def test_canonical_json_results_and_figures_exist():
    expected_jsons = [
        "results/pq_protocols_spqr.json",
        "results/pq_protocols_mls_etk.json",
        "results/pq_protocols_composite_sigs.json",
        "results/pq_protocols_hpke_malbind.json",
        "results/pq_protocols_audit.json",
        "results/pq_protocols_summary.json",
    ]
    for rel in expected_jsons:
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing JSON artifact: {rel}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0

    expected_figs = [
        "reports/figures/pq_protocols_spqr_healing.png",
        "reports/figures/pq_protocols_mls_etk.png",
        "reports/figures/pq_protocols_composite_matrix.png",
        "reports/figures/pq_protocols_hpke_malbind.png",
    ]
    for rel in expected_figs:
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing figure artifact: {rel}"
        assert p.stat().st_size > 20_000, f"Figure too small/corrupt: {rel}"
