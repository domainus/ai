"""Comprehensive pytest suite for the NIST IR 8214C (Jan 2026) Multi-Party
Threshold Signatures (MPTS) cryptanalysis research package."""

from __future__ import annotations

import json
from pathlib import Path
import random

import pytest

from research.nist_mpts_threshold.dkls23_cggmp21_audit import (
    audit_cggmp21_parameter_profiles,
    crt_combine,
    jacobi_symbol,
    nfs_classical_security_bits,
    next_prime,
    paillier_blum_soundness_check,
    run_bitforge_small_factor_mta_experiment,
    run_dkls23_split_view_audit,
)
from research.nist_mpts_threshold.ec_curves import (
    P256,
    SECP256K1,
    lagrange_coeff,
    shamir_reconstruct,
    shamir_split,
)
from research.nist_mpts_threshold.hnp_lattice_ecdsa import (
    _python_lll_fallback,
    build_recentered_hnp_cvp_basis,
    generate_biased_ecdsa_hnp_samples,
    hnp_theoretical_cliff_table,
    solve_hnp_single_instance,
    threshold_nonce_dilution_analysis,
)
from research.nist_mpts_threshold.ros_wagner_schnorr import (
    compute_256bit_ros_wagner_frontier,
    run_benhamouda_ros_attack,
    run_frost2_vs_frost2plus_tssuf_malleability,
    run_frost_binding_ros_defense_experiment,
    wagner_ktree_solve,
)
from research.nist_mpts_threshold.symbolic_and_audit import (
    run_adversarial_self_audit,
    verify_symbolic_proofs,
)


# =============================================================================
# 1. Elliptic Curves, Shamir, Schnorr, & ECDSA Primitives
# =============================================================================

@pytest.mark.parametrize("curve", [SECP256K1, P256])
def test_ec_curves_and_primitives(curve):
    assert curve.is_on_curve(curve.G)
    assert curve.mul(curve.q) is None
    rng = random.Random(101)
    d = rng.randrange(1, curve.q)
    Q = curve.mul(d)
    assert Q is not None and curve.is_on_curve(Q)

    # Shamir split & Lagrange reconstruction across different quorums
    shares = shamir_split(d, t=3, n=5, q=curve.q, rng=rng)
    assert shamir_reconstruct(shares, (1, 2, 3), curve.q) == d
    assert shamir_reconstruct(shares, (2, 4, 5), curve.q) == d
    assert sum(lagrange_coeff(i, (1, 3, 5), curve.q) for i in (1, 3, 5)) % curve.q == 1

    # Schnorr & ECDSA sign/verify
    k = rng.randrange(1, curve.q)
    R = curve.mul(k)
    msg = b"nist-ir-8214c-test"
    c = curve.schnorr_challenge(R, Q, msg)
    z = (k + c * d) % curve.q
    assert curve.schnorr_verify(Q, msg, R, z)
    assert not curve.schnorr_verify(Q, b"wrong-msg", R, z)

    h = curve.hash_to_scalar(b"TEST-ECDSA", msg)
    sig = curve.ecdsa_sign(d, h, k)
    assert curve.ecdsa_verify(Q, h, sig)
    assert not curve.ecdsa_verify(Q, (h + 1) % curve.q, sig)


# =============================================================================
# 2. Deliverable 1: ROS, Wagner k-Tree, Binding Defenses, FROST2 vs FROST2+
# =============================================================================

@pytest.mark.parametrize("curve", [SECP256K1, P256])
def test_benhamouda_ros_256bit_live_forgery(curve):
    res = run_benhamouda_ros_attack(curve, seed=1234)
    assert res["concurrent_sessions_ell"] == 256
    assert res["forgery_verified"] is True
    assert res["target_msg_never_signed_by_honest"] is True
    assert res["ros_linear_identity_exact"] is True


@pytest.mark.parametrize("b_bits,k", [(16, 2), (24, 4), (28, 8), (40, 16)])
def test_wagner_ktree_live_solver(b_bits, k):
    res = wagner_ktree_solve(b_bits=b_bits, k=k, seed=4242, target=0xCAFE % (1 << b_bits))
    assert res["found"] is True
    assert res["verified"] is True
    assert 1.0 <= res["ratio_emp_to_theo"] <= 15.0


def test_256bit_ros_wagner_frontier_monotonic():
    frontier = compute_256bit_ros_wagner_frontier()
    by_ell = {r["concurrent_sessions_ell"]: r for r in frontier}
    assert by_ell[1]["naive_2round_log2_ops"] == 128.0
    assert by_ell[16]["naive_2round_log2_ops"] < 60.0
    assert by_ell[256]["naive_2round_log2_ops"] == 16.0
    assert all(r["frost2_musig2_log2_ops"] == 128.0 for r in frontier)


@pytest.mark.parametrize("curve", [SECP256K1, P256])
def test_frost_and_musig2_binding_factor_defenses(curve):
    res = run_frost_binding_ros_defense_experiment(curve, seed=2026, n_trials=3)
    for name, info in res["schemes"].items():
        assert info["honest_sign_verified"] is True, f"{name} honest sign failed"
        assert info["ros_forgeries_succeeded"] == 0, f"{name} allowed ROS forgery"
        assert info["binding_defense_holds"] is True, f"{name} binding defense failed"


@pytest.mark.parametrize("curve", [SECP256K1, P256])
def test_frost2_tsuf3_vs_rfc9591_and_frost2plus(curve):
    res = run_frost2_vs_frost2plus_tssuf_malleability(curve, seed=777)
    # FROST2 (shared rho) is broken under TS-UF-3 rogue-token Lagrange rescaling,
    # while NOT violating TS-SUF-2 (honest P_1 did sign msg).
    assert res["frost2_shared_rho"]["ts_uf3_rogue_token_forgery_valid"] is True
    assert res["frost2_shared_rho"]["violates_ts_suf2"] is False
    assert res["frost2_shared_rho"]["violates_ts_uf3"] is True

    # RFC 9591 FROST1 (per-signer rho_i) defeats it with exact algebraic residual
    assert res["frost1_rfc9591_per_signer_rho"]["ts_uf3_rogue_token_forgery_valid"] is False
    assert res["frost1_rfc9591_per_signer_rho"]["algebraic_obstruction_residual_exact"] is True

    # FROST2+ (authenticated tokens) rejects rogue token while keeping O(1) scalar mul
    assert res["frost2_plus_authenticated_tokens"]["honest_token_verified"] is True
    assert res["frost2_plus_authenticated_tokens"]["forged_rogue_token_rejected"] is True
    assert res["frost2_plus_authenticated_tokens"]["aggregate_R_scalar_muls"] == 1

    # Aggregate-hash FROST2 allows split-list B_1 != B_2 malleability
    assert res["frost2_agghash_split_list"]["split_list_forgery_valid"] is True


# =============================================================================
# 3. Deliverable 2: DKLs23 (Segev 2026/929) & CGGMP21 Paillier / BitForge
# =============================================================================

@pytest.mark.parametrize("curve", [SECP256K1, P256])
def test_dkls23_segev_split_view_zero_overclaiming(curve):
    res = run_dkls23_split_view_audit(curve, seed=888)
    assert res["honest_3of3_ecdsa_verified"] is True
    sv = res["segev_2026_split_view_audit"]
    assert sv["honest_P1_sig_valid"] is True
    assert sv["honest_P2_sig_valid"] is True
    assert sv["distinct_nonces_r1_neq_r2"] is True
    assert sv["statistical_uc_broken"] is True
    assert sv["computational_uc_broken"] is False
    assert sv["computational_security_bits"] == 128
    assert sv["segev_patch_extra_bytes_per_party"] == 33
    assert sv["segev_patch_extra_rounds"] == 0
    assert sv["segev_patch_restores_statistical_uc"] is True


def test_cggmp21_parameter_profiles_and_nfs():
    assert 111.0 <= nfs_classical_security_bits(2048) <= 113.0
    assert 128.0 <= nfs_classical_security_bits(3072) <= 136.0
    profs = {p["profile"]: p for p in audit_cggmp21_parameter_profiles()}
    assert profs["CGGMP21-3072 Production (2024+ / NIST-aligned)"]["effective_security_bits"] >= 128.0
    assert profs["CGGMP21-2048 Paper Baseline (ePrint 2021/060)"]["paillier_nfs_classical_bits"] < 120.0
    assert profs["Misconfigured Slack A (ell'=2*ell=512, ignores eps=512)"]["mta_statistical_hiding_bits"] == -512
    assert profs["Unpatched Legacy (BitForge / CVE-2023-33241: no Pi^fac)"]["effective_security_bits"] < 10.0


def test_bitforge_live_extraction_and_pi_mod_vs_pi_fac_separation():
    res = run_bitforge_small_factor_mta_experiment(SECP256K1, seed=999)
    assert res["malformed_N_bits"] >= 2046
    assert res["queries_needed"] == 16
    assert res["exact_256bit_share_recovered"] is True
    sep = res["defense_separation"]
    assert sep["valid_blum_biprime"]["overall_accepted"] is True
    assert sep["bitforge_17prime"]["overall_accepted"] is False
    # Crucial separation: 2-prime small-factor Blum bypasses Pi^mod alone, caught by Pi^fac!
    assert sep["sneaky_2prime_small_factor_blum"]["bypasses_pi_mod_alone"] is True
    assert sep["sneaky_2prime_small_factor_blum"]["caught_by_pi_fac"] is True
    assert sep["sneaky_2prime_small_factor_blum"]["overall_accepted"] is False
    # CRT & Jacobi sanity
    val, mod = crt_combine([2, 3, 2], [3, 5, 7])
    assert val == 23 and mod == 105
    assert jacobi_symbol(2, 7) == 1 and jacobi_symbol(3, 7) == -1


# =============================================================================
# 4. Deliverable 3: Live HNP / LLL / BKZ / BDD-Predicate & MPTS Nonce Dilution
# =============================================================================

@pytest.mark.parametrize("curve", [SECP256K1, P256])
def test_hnp_real_256bit_curve_recovery(curve):
    res = solve_hnp_single_instance(
        q=curve.q,
        q_bits=256,
        b_leak=8,
        m_sigs=36,
        seed=555,
        method="lll",
        use_bdd_predicate=True,
        curve=curve,
        use_real_ec_r=True,
    )
    assert res["recovered"] is True
    assert res["verified_against_real_ec_pubkey"] is True


def test_hnp_b5_bdd_and_b1_calibrated_and_python_fallback():
    # Live 256-bit b=5 bits recovery via LLL + Sliced BDD-Predicate on real secp256k1 signatures
    r5 = solve_hnp_single_instance(
        q=SECP256K1.q, q_bits=256, b_leak=5, m_sigs=66, seed=3185, method="lll", use_bdd_predicate=True, bdd_node_limit=2_500_000, curve=SECP256K1, use_real_ec_r=True
    )
    assert r5["recovered"] is True and r5["verified_against_real_ec_pubkey"] is True

    # Live b=1 bit recovery on 48-bit full-range calibrated prime order via BKZ-20 + BDD-Predicate
    q48 = next_prime((1 << 48) - 10000)
    r1 = solve_hnp_single_instance(
        q=q48, q_bits=48, b_leak=1, m_sigs=56, seed=81003, method="bkz", beta=20, max_tours=8, use_bdd_predicate=True, bdd_node_limit=3_000_000
    )
    assert r1["recovered"] is True

    # Pure-Python LLL fallback sanity on small 64-bit b=8 HNP lattice
    q64 = next_prime((1 << 64) - 10000)
    rng = random.Random(17)
    d_true = rng.randrange(1, q64)
    ts, _ = generate_biased_ecdsa_hnp_samples(q64, 64, 8, 12, d_true, rng)
    M, _ = build_recentered_hnp_cvp_basis(q64, 64, 8, ts)
    R_py, swaps_py = _python_lll_fallback(M)
    assert len(R_py) == 13 and swaps_py > 0

    # Theoretical cliff & MPTS dilution invariants
    tbl = hnp_theoretical_cliff_table(256)
    assert len(tbl) == 7
    dil = threshold_nonce_dilution_analysis(8)
    assert dil[0]["aggregate_bias_if_all_t_biased_bits"] == 8.0
    assert all(row["aggregate_bias_if_1_honest_unbiased_bits"] == 0.0 for row in dil)


# =============================================================================
# 5. Deliverable 4: SymPy Symbolic Proofs, Adversarial Self-Audits, JSON & Figures
# =============================================================================

def test_sympy_symbolic_proofs():
    proofs = verify_symbolic_proofs()
    assert len(proofs) == 6
    assert all(p["verified"] is True for p in proofs.values())


def test_canonical_json_audits_and_figures_exist():
    results_dir = Path("results")
    for fname in (
        "nist_mpts_ros_frost_musig2.json",
        "nist_mpts_dkls23_cggmp21.json",
        "nist_mpts_hnp_lattice.json",
        "nist_mpts_symbolic_audit.json",
    ):
        p = results_dir / fname
        assert p.exists() and p.stat().st_size > 500, f"Missing or tiny canonical JSON: {p}"
        json.loads(p.read_text())

    audit = run_adversarial_self_audit(results_dir=results_dir)
    assert audit["all_audits_passed"] is True, f"Audit failed: {audit}"

    fig_dir = Path("reports/figures")
    for fig_name in (
        "nist_mpts_ros_wagner_frontier.png",
        "nist_mpts_frost2_tssuf_and_dkls23.png",
        "nist_mpts_cggmp21_slack_and_bitforge.png",
        "nist_mpts_hnp_bit_leakage_cliff.png",
    ):
        fp = fig_dir / fig_name
        assert fp.exists() and fp.stat().st_size > 10_000, f"Missing or empty figure: {fp}"
