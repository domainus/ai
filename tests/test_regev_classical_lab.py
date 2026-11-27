"""Tests for Option 3 Engine Speedup & Path 3 Regev Classical Surrogates / Post-Processing Lab."""

from __future__ import annotations

import math
import random

import sympy

from research.factoring.math_utils import generate_balanced_semiprime, sieve_primes, verify_factorization
from research.factoring.mv_frontiers import generate_multipower_rsa
from research.factoring.native_lll import NATIVE_LLL_AVAILABLE, lll_gmp_c
from research.factoring.regev_2023 import regev_oracle_dual_samples
from research.factoring.regev_classical_lab import (
    fejer_proximity_surrogate_audit,
    hybrid_l0_syndrome_denoise_audit,
    jacobi_parity_fft_audit,
    regev_corrupted_shot_audit,
    regev_high_dim_live_factor,
    regev_oversampling_and_bkz_sweep,
    regev_postprocess_v2,
    regev_quantized_phase_sweep,
    smooth_subgroup_projection_audit,
    zero_collision_spectral_flatness_audit,
)
from research.factoring.unravel_solvers import multipower_mixed_ep_factor


def test_option3_unimodularity_and_coppersmith_speedup() -> None:
    assert NATIVE_LLL_AVAILABLE is True
    rng = random.Random(8101)
    sq_dim = 18
    sq_basis = [[rng.randint(-50, 50) for _ in range(sq_dim)] for _ in range(sq_dim)]
    det_in = abs(int(sympy.Matrix(sq_basis).det()))
    assert det_in > 0

    sq_red = lll_gmp_c(sq_basis, delta=0.99)
    assert abs(int(sympy.Matrix(sq_red).det())) == det_in
    unimod = sympy.Matrix(sq_basis).T.LUsolve(sympy.Matrix(sq_red).T)
    assert all(val.is_Integer for val in unimod)

    # Verify Option 3 upgrade strictly beats 6.95s prior baseline on 256b MP Mixed-(e, p) dim=55
    inst = generate_multipower_rsa(bits=256, r=2, delta=0.223, seed=6001)
    res = multipower_mixed_ep_factor(inst["n"], inst["e"], delta_target=0.223, r=2, te=9, tp=4)
    assert res["solved"] is True
    assert res["dim"] == 55
    assert res["factors"] == {inst["p"]: 2, inst["q"]: 1}
    assert res["lll_ms"] < 5800.0


def test_option3_ld80_regev_100d_speedup_and_fallback() -> None:
    # 1. Hardware 80-bit LD + Batch-U Regev dim=100 solves <1.5s (vs 6.88s baseline)
    res100 = regev_high_dim_live_factor(
        bits=128, d=16, m_samp=84, s_bits=36, log2_sigma=-24.0, seed=8001
    )
    assert res100["solved"] is True
    assert res100["verified"] is True
    assert res100["dim"] == 100
    assert res100["lll_ms"] < 1500.0

    # 2. Cancellation > 42 bits (S = 2^64, sigma = 2^-30) cleanly triggers exact mpf fallback
    rng = random.Random(8102)
    n48, p48, q48 = generate_balanced_semiprime(48, rng)
    primes = [pr for pr in sieve_primes(100) if math.gcd(pr, n48) == 1][:8]
    scale_hi = 1 << 64
    W_hi = regev_oracle_dual_samples(p48, q48, primes, 16, sigma=2**-30, scale_S=scale_hi, rng=rng)
    post = regev_postprocess_v2(n48, primes, W_hi, scale_S=scale_hi, use_bkz=False)
    assert post["solved"] is True
    assert post["factor"] in (p48, q48)
    assert verify_factorization(n48, {p48: 1, q48: 1})


def test_zero_collision_spectral_flatness_exact_and_collision_spike() -> None:
    audit = zero_collision_spectral_flatness_audit(
        bits=24, d=4, sample_size=128, n_chars=256, n_probes=16, seed=8001
    )
    assert audit["exact_identity_max_err"] < 1e-12
    assert audit["clean_has_signal"] is False
    assert abs(audit["clean_z_score"]) < 3.0
    assert audit["coll_snr"] > 2.0
    assert audit["coll_z_score"] > 4.0


def test_fejer_proximity_no_signal() -> None:
    audit = fejer_proximity_surrogate_audit(
        bits=24, d=4, sample_size=128, max_freq_A=64, n_probes=16, seed=8001
    )
    assert audit["has_significant_signal"] is False
    assert abs(audit["z_score"]) < 3.0


def test_jacobi_parity_fft_exact_mod2() -> None:
    audit = jacobi_parity_fft_audit(bits=32, d=4, grid_L=8, seed=8001)
    assert audit["parity_only_exact"] is True
    assert audit["peak_power"] > 0.999999
    assert audit["non_peak_max"] < 1e-12
    assert audit["peak_w"] == audit["expected_parity_w"]


def test_smooth_subgroup_collapses_to_pollard_pm1() -> None:
    audit = smooth_subgroup_projection_audit(
        bits_smooth=96, bits_unconstrained=64, smooth_bound=1000, d=8, seed=8001
    )
    assert audit["smooth_factored"] is True
    assert audit["unconstrained_factored"] is False
    assert audit["collapses_to_pollard_pm1"] is True


def test_hybrid_l0_syndrome_denoising_improves_noise_cliff() -> None:
    audit = hybrid_l0_syndrome_denoise_audit(bits=48, d=6, m_samp=16, k_rels=3, seed=8001)
    assert audit["trivial_rels_cannot_factor_alone"] is True
    assert audit["empirical_noise_ratio"] < 0.85
    assert audit["denoised_max_log2_sigma"] is not None
    if audit["raw_max_log2_sigma"] is not None:
        assert audit["denoised_max_log2_sigma"] >= audit["raw_max_log2_sigma"] + 0.5


def test_regev_oversampling_improves_noise_tolerance_64b() -> None:
    sweep = regev_oversampling_and_bkz_sweep(
        bits=64,
        d=8,
        m_values=(12, 32),
        log2_sigma_values=[0.5 * k for k in range(-44, -20)],
        seed=8001,
        run_bkz=False,
    )
    assert sweep["unconstrained"] is True
    r12, r32 = sweep["rows"][0], sweep["rows"][1]
    assert r12["lll_max_log2_sigma"] is not None
    assert r32["lll_max_log2_sigma"] is not None
    assert r32["lll_max_log2_sigma"] >= r12["lll_max_log2_sigma"] + 2.0


def test_regev_bkz20_beats_or_matches_lll_96b() -> None:
    sweep = regev_oversampling_and_bkz_sweep(
        bits=96,
        d=12,
        m_values=(36,),
        log2_sigma_values=[0.5 * k for k in range(-34, -26)],
        seed=8001,
        run_bkz=True,
        beta=20,
        max_tours=2,
    )
    row = sweep["rows"][0]
    assert row["lll_max_log2_sigma"] is not None
    assert row["bkz_max_log2_sigma"] is not None
    assert row["bkz_max_log2_sigma"] >= row["lll_max_log2_sigma"]


def test_regev_coarse_quantized_64b_unconstrained() -> None:
    q_res = regev_quantized_phase_sweep(
        bits=64, d=8, m_samp=24, q_bits_list=(7, 8, 12), seed=8001, run_bkz=False
    )
    assert q_res["unconstrained"] is True
    by_q = {r["q_bits"]: r for r in q_res["rows"]}
    assert by_q[7]["lll_solved"] is False
    assert q_res["q_min_lll"] is not None and q_res["q_min_lll"] <= 12


def test_regev_ransac_recovers_45pct_corrupted_shots() -> None:
    audit = regev_corrupted_shot_audit(
        bits=64,
        d=8,
        m_total=36,
        bad_fracs=(0.45,),
        m_sub=12,
        log2_sigma=-18.0,
        max_trials=300,
        seed=8001,
    )
    assert audit["unconstrained"] is True
    row = audit["rows"][0]
    assert row["naive_solved"] is False
    assert row["ransac_solved"] is True


def test_regev_live_128b_and_256b_high_dim_factoring() -> None:
    r128 = regev_high_dim_live_factor(bits=128, d=16, m_samp=48, s_bits=36, log2_sigma=-24.0, seed=8001)
    r256 = regev_high_dim_live_factor(bits=256, d=22, m_samp=66, s_bits=48, log2_sigma=-40.0, seed=8257)
    for res in (r128, r256):
        assert res["solved"] is True
        assert res["verified"] is True
        assert res["lll_ms"] < 2000.0
