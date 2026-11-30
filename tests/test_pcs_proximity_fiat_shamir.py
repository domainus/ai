"""Comprehensive verification suite for Post-Crites-Stewart (ePrint 2025/2046)
Reed-Solomon Proximity Gaps, PCS Soundness Repricing, and Fiat-Shamir / KRS
(CRYPTO 2025) Grinding Cryptanalysis.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from research.pcs_proximity_fiat_shamir.adversarial_audit import (
    run_adversarial_audits,
    run_full_audit,
    run_sympy_symbolic_proofs,
)
from research.pcs_proximity_fiat_shamir.fields import (
    BABYBEAR,
    DEPLOYED_FIELDS,
    F257,
    F65537,
    GOLDILOCKS,
    KOALABEAR,
    MERSENNE31,
    STARK252,
    berlekamp_welch_unique_decode,
    fp2_pow,
    fri_fold_2to1,
    intt_radix2,
    is_rs_codeword,
    m31_circle_generator,
    m31_circle_subgroup,
    rs_encode,
)
from research.pcs_proximity_fiat_shamir.live_experiments import (
    forge_chained_sumcheck_fiat_shamir,
    run_extension_degree_grinding_bounds,
    run_fri_query_vs_commit_grinding_race,
)
from research.pcs_proximity_fiat_shamir.rs_counterexamples import (
    binary_entropy,
    compute_volume_packing_capacity_wall,
    johnson_list_size_bound,
    johnson_radius,
    verify_coset_sumset_correlated_agreement_counterexample,
    verify_coset_vanishing_list_explosion,
    verify_m31_circle_list_explosion,
)
from research.pcs_proximity_fiat_shamir.soundness_repricing import (
    DEPLOYED_CONFIGS,
    evaluate_config,
    query_bits_per_sample,
    run_soundness_repricing,
)


# ---------------------------------------------------------------------------
# 1. Exact Finite-Field, NTT, Circle Group, and Berlekamp-Welch Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field", [F257, F65537, BABYBEAR, KOALABEAR, GOLDILOCKS, STARK252])
def test_deployed_field_ntt_and_berlekamp_welch_exact(field):
    n = 16
    k = 4
    omega = field.subgroup_generator(n)
    H = field.multiplicative_subgroup(n)
    assert len(set(H)) == n
    coeffs = [7, 13, 29, 41]
    cw = rs_encode(coeffs, omega, n, field.p)
    assert is_rs_codeword(cw, k, omega, field.p)
    rec = intt_radix2(cw, omega, field.p)
    assert rec[:k] == coeffs and all(c == 0 for c in rec[k:])

    # Corrupt up to unique decoding radius e = floor((16 - 4)/2) = 6 -> test 5 errors
    corrupted = list(cw)
    for idx in (0, 3, 7, 11, 14):
        corrupted[idx] = (corrupted[idx] + 99) % field.p
    assert not is_rs_codeword(corrupted, k, omega, field.p)
    decoded = berlekamp_welch_unique_decode(corrupted, H, k, field.p)
    assert decoded == coeffs


def test_mersenne31_circle_group_exact_order():
    p = MERSENNE31.p
    assert p == (1 << 31) - 1
    g = m31_circle_generator()
    assert (g[0] * g[0] + g[1] * g[1]) % p == 1
    assert fp2_pow(g, 1 << 30, p) == (p - 1, 0)
    assert fp2_pow(g, 1 << 31, p) == (1, 0)
    sub = m31_circle_subgroup(64)
    assert len(set(sub)) == 64
    assert all((pt[0] * pt[0] + pt[1] * pt[1]) % p == 1 for pt in sub)


def test_fri_2to1_folding_exact_algebraic_identity():
    p = BABYBEAR.p
    n_orig = 32
    H_orig = BABYBEAR.multiplicative_subgroup(n_orig)
    H_half = [pow(x, 2, p) for x in H_orig[: n_orig // 2]]
    # f(x) = u0(x^2) + x * u1(x^2) with u0(y) = y^3 + 5y, u1(y) = 2y^2 + 11
    f_evals = [
        (pow(x, 6, p) + 5 * pow(x, 2, p) + x * (2 * pow(x, 4, p) + 11)) % p
        for x in H_orig
    ]
    alpha = 1234567
    folded = fri_fold_2to1(f_evals, H_orig, alpha, p)
    expected = [
        ((pow(y, 3, p) + 5 * y) + alpha * (2 * pow(y, 2, p) + 11)) % p
        for y in H_half
    ]
    assert folded == expected


# ---------------------------------------------------------------------------
# 2. Constructive RS Proximity-Gap Counterexamples (Theorems 1A, 1B, 1C)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "field,s,m,r,expected_L",
    [
        (F257, 16, 4, 5, 4368),
        (BABYBEAR, 16, 16, 5, 4368),
        (KOALABEAR, 16, 16, 5, 4368),
        (GOLDILOCKS, 16, 16, 5, 4368),
        (BABYBEAR, 32, 8, 9, 28048800),
    ],
)
def test_theorem_1a_coset_vanishing_list_explosion(field, s, m, r, expected_L):
    res = verify_coset_vanishing_list_explosion(field, s=s, m=m, r=r, max_verify_codewords=64)
    assert res["johnson_radius"] < res["delta"] < res["capacity_radius"]
    assert res["exact_constructed_list_size"] == expected_L
    assert res["verified_distinct_codewords"] == 64
    assert res["all_distances_exact"] is True


def test_theorem_1a_m31_circle_group_list_explosion():
    res = verify_m31_circle_list_explosion(s=16, m=8, r=5, max_verify_codewords=48)
    assert res["johnson_radius"] < res["delta"] < res["capacity_radius"]
    assert res["exact_constructed_list_size"] == 4368
    assert res["verified_distinct_codewords"] == 48


@pytest.mark.parametrize("r,expected_bad_f257", [(4, 257), (6, 257), (10, 257)])
def test_theorem_1b_zero_ca_full_line_f257(r, expected_bad_f257):
    res = verify_coset_sumset_correlated_agreement_counterexample(
        F257, s=16, m=4, r=r, sample_verify_bad_alphas=32
    )
    assert res["correlated_agreement_exists"] is False
    assert res["johnson_radius"] < res["delta"] < res["capacity_radius"]
    assert res["u1_min_distance_lower_bound"] > res["delta"]
    assert res["exact_distinct_bad_alphas_in_Fp"] == expected_bad_f257
    assert res["bad_challenge_fraction_in_Fp"] == pytest.approx(1.0)
    assert res["verified_bad_alphas_live"] == 32


def test_theorem_1b_prime_independent_sumset_babybear_koalabear_goldilocks():
    r_bb = verify_coset_sumset_correlated_agreement_counterexample(
        BABYBEAR, s=16, m=16, r=6, sample_verify_bad_alphas=16
    )
    r_kb = verify_coset_sumset_correlated_agreement_counterexample(
        KOALABEAR, s=16, m=16, r=6, sample_verify_bad_alphas=16
    )
    r_gl = verify_coset_sumset_correlated_agreement_counterexample(
        GOLDILOCKS, s=16, m=16, r=6, sample_verify_bad_alphas=16
    )
    # Exact cyclotomic sumset cardinality and antipodal-pair max multiplicity C(8,3)=56
    assert r_bb["exact_distinct_bad_alphas_in_Fp"] == 3025
    assert r_kb["exact_distinct_bad_alphas_in_Fp"] == 3025
    assert r_gl["exact_distinct_bad_alphas_in_Fp"] == 3025
    assert r_bb["max_list_multiplicity_per_bad_alpha"] == 56
    # Subfield-trap honesty: over F_{p^4}, prob <= p^-3
    assert r_bb["log2_bad_prob_Fp4_subfield_trapped"] < -92.7


def test_theorem_1c_volume_packing_capacity_wall():
    rows = compute_volume_packing_capacity_wall()
    bb_base_half = next(
        r for r in rows if r["field_config"] == "BabyBear_base" and r["rho"] == 0.5
    )
    assert bb_base_half["H2_rho"] == pytest.approx(1.0, abs=1e-6)
    assert bb_base_half["volume_wall_eta_cap"] == pytest.approx(1.0 / BABYBEAR.bits, abs=1e-4)
    assert bb_base_half["johnson_radius"] < bb_base_half["effective_qary_capacity_delta"] < 0.5


# ---------------------------------------------------------------------------
# 3. Soundness Repricing Across Deployed zkVM & PCS Parameter Sets
# ---------------------------------------------------------------------------

def test_per_query_bits_exact_hierarchy():
    for lb in (1, 2, 3, 4):
        b_cap = query_bits_per_sample(lb, "capacity")
        b_j = query_bits_per_sample(lb, "johnson_asymptotic")
        b_j16 = query_bits_per_sample(lb, "johnson_finite_m", m=16.0)
        b_udr = query_bits_per_sample(lb, "udr")
        assert b_cap == pytest.approx(2.0 * b_j)
        assert b_cap > b_j > b_j16 > b_udr
        assert b_udr < 1.0  # UDR strictly capped below 1 bit/query for all rho > 0


def test_all_deployed_configs_repricing_invariants():
    res = run_soundness_repricing()
    assert len(res["deployed_configs"]) == 14
    for row in res["deployed_configs"]:
        # Optimistic capacity > provable Johnson tight >= provable Johnson classic BCIKS
        assert row["capacity_total_bits"] > row["johnson_tight_opt"]["total_bits"]
        assert row["johnson_tight_opt"]["total_bits"] >= row["johnson_bciks_opt"]["total_bits"] - 1e-6
        assert row["johnson_tight_opt"]["total_bits"] < 70.0  # All 14 configs drop below 70b!
        # Restoring 100b / 128b requires >= 2x queries and PoW-only is infeasible
        assert row["restore_100b"]["queries_johnson_finite_m"] >= 2 * row["num_queries"]
        assert row["restore_128b"]["queries_johnson_finite_m"] > row["restore_100b"]["queries_johnson_finite_m"]
        assert row["restore_100b"]["pow_only_feasible"] is False
        # 31-bit ext4 configs need ext upgrade for 128b zero-commit-PoW; Felt252 does not
        if row["field_name"] in ("BabyBear", "KoalaBear", "Mersenne31"):
            assert row["restore_128b"]["min_ext_degree_no_commit_pow"] == 6
            assert row["restore_128b"]["min_ext_degree_with_16b_commit_pow"] == 5
        elif row["field_name"] == "Stark252":
            assert row["restore_128b"]["min_ext_degree_no_commit_pow"] == 1
            assert row["restore_128b"]["commit_pow_bits_needed_tight"] == 0


# ---------------------------------------------------------------------------
# 4. Live Multi-Round SHA-256 Fiat-Shamir Forgery & Extension-Degree Bounds
# ---------------------------------------------------------------------------

def test_live_sha256_fiat_shamir_forgery_verified_and_tamper_evident():
    res = forge_chained_sumcheck_fiat_shamir(p=257, num_stages=5, degree=2, seed=777)
    assert res["all_claims_mathematically_false"] is True
    assert res["strict_verifier_accepted"] is True
    assert res["tamper_check_rejected"] is True
    # Speedup over naive Schwartz-Zippel product (257/2)^5 ~ 2^35 must exceed 2^20x!
    assert res["log2_speedup_vs_naive_sz"] > 20.0


def test_fri_query_grinding_live_race():
    race = run_fri_query_vs_commit_grinding_race(seed=123)
    assert len(race["query_grinding_trials"]) == 4
    # Empirical SHA-256 hashes should stay within a reasonable stochastic factor of theory
    for row in race["query_grinding_trials"]:
        assert row["empirical_sha256_hashes"] >= 1
        assert 0.02 <= row["ratio_emp_to_theory"] <= 15.0


def test_extension_degree_grinding_bounds_matrix():
    out = run_extension_degree_grinding_bounds()
    mat = out["extension_degree_matrix"]
    bb4 = next(r for r in mat if r["field"] == "BabyBear" and r["ext_degree"] == 4)
    bb5 = next(r for r in mat if r["field"] == "BabyBear" and r["ext_degree"] == 5)
    bb6 = next(r for r in mat if r["field"] == "BabyBear" and r["ext_degree"] == 6)
    gl2 = next(r for r in mat if r["field"] == "Goldilocks" and r["ext_degree"] == 2)
    gl3 = next(r for r in mat if r["field"] == "Goldilocks" and r["ext_degree"] == 3)

    assert bb4["johnson_tight_commit_ceiling_N22_bits"] < 100.0
    assert bb4["sz_multi_round_grover_quantum_bits"] < 64.0
    assert 100.0 < bb5["johnson_tight_commit_ceiling_N22_bits"] < 128.0
    assert bb6["johnson_tight_commit_ceiling_N22_bits"] > 128.0
    assert gl2["johnson_tight_commit_ceiling_N22_bits"] < 100.0
    assert gl3["johnson_tight_commit_ceiling_N22_bits"] > 128.0


# ---------------------------------------------------------------------------
# 5. SymPy Symbolic Proofs, Adversarial Self-Audits, JSON & Figures Integrity
# ---------------------------------------------------------------------------

def test_sympy_symbolic_proofs_all_pass():
    proofs = run_sympy_symbolic_proofs()
    assert len(proofs) == 6
    assert all(p["passed"] for p in proofs.values())


def test_adversarial_self_audits_all_pass():
    audits = run_adversarial_audits()
    assert len(audits) == 8
    assert all(a["passed"] for a in audits.values())


def test_canonical_json_artifacts_and_figures_exist():
    expected_jsons = [
        Path("results/pcs_rs_counterexamples.json"),
        Path("results/pcs_soundness_repricing.json"),
        Path("results/pcs_live_experiments.json"),
        Path("results/pcs_adversarial_audit.json"),
    ]
    for path in expected_jsons:
        assert path.exists(), f"Missing canonical JSON artifact: {path}"
        data = json.loads(path.read_text())
        assert "experiment" in data

    expected_figs = [
        Path("reports/figures/pcs_proximity_bounds_and_counterexamples.png"),
        Path("reports/figures/pcs_zkvm_soundness_repricing.png"),
        Path("reports/figures/pcs_fri_folding_and_fs_grinding.png"),
        Path("reports/figures/pcs_extension_degree_grinding_matrix.png"),
    ]
    for fig in expected_figs:
        assert fig.exists() and fig.stat().st_size > 50_000, f"Missing/tiny figure: {fig}"
