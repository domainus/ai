"""Tests for RTX 5080 GPU Schnorr CVP lab, Parity-Shielding Theorem, and Smoothness Bias."""

from __future__ import annotations

import random

import pytest
import torch

from research.factoring.math_utils import generate_balanced_semiprime, sieve_primes, verify_factorization
from research.factoring.schnorr_gpu_lab import (
    audit_smoothness_bias,
    evolve_schnorr_weights,
    gpu_klein_sample_schnorr,
    schnorr_v2_factor,
)


def test_parity_shielding_theorem_exact_even_rates():
    rng = random.Random(2025)
    n, p, q = generate_balanced_semiprime(48, rng)
    assert n & 1 == 1
    fb = sieve_primes(2000)[:160]
    d = 20

    # Parity-shielded (2 skipped from lattice): EVERY odd-N residue |u - vN| is EVEN (100%)
    res_p2 = gpu_klein_sample_schnorr(
        n, fb[1 : 1 + d], fb, [128] * d, log_prec_bits=26.0, n_samples=2048, seed=7
    )
    assert res_p2["unique_candidates"] > 100
    assert res_p2["div2_rate"] == pytest.approx(1.0)

    # Canonical lattice (2 included): small-2 exponent != 0 makes residue ODD unless 2 skipped
    res_can = gpu_klein_sample_schnorr(
        n, fb[:d], fb, [128] * d, log_prec_bits=26.0, n_samples=2048, seed=7
    )
    assert res_can["unique_candidates"] > 100
    assert res_can["div2_rate"] < 0.70


def test_gpu_klein_sampler_runs_on_cuda_and_harvests_relations():
    assert torch.cuda.is_available() is True
    rng = random.Random(303)
    n, _, _ = generate_balanced_semiprime(48, rng)
    fb = sieve_primes(2000)[:160]
    d = 20
    res = gpu_klein_sample_schnorr(
        n,
        fb[4 : 4 + d],
        fb,
        [128] * d,
        log_prec_bits=26.0,
        n_samples=4096,
        use_bkz_beta=10,
        bkz_tours=2,
        seed=11,
    )
    assert "cuda" in res["device"]
    assert res["smooth_count"] > 0
    assert len(res["relations"]) >= res["smooth_count"]

    # Algebraically verify a harvested relation: (-1)^sign * prod p_j^{exps_j} === (r_mod)^2?
    # Recall full_exps = u_exps + rem_exps where u === (-1)^sign * rem (mod N) => u * rem === (-1)^sign * rem^2
    rel = res["relations"][0]
    lhs = 1
    for p_val, e_cnt in zip(fb, rel["exps"]):
        if e_cnt:
            lhs = (lhs * pow(p_val, e_cnt, n)) % n
    if rel["lp"] > 1:
        lhs = (lhs * rel["lp"]) % n
    rhs = pow(rel["r_mod"], 2, n)
    if rel["sign_neg"]:
        rhs = (-rhs) % n
    assert lhs == rhs


@pytest.mark.parametrize("bits", [48, 56])
def test_schnorr_v2_end_to_end_factors_semiprimes(bits: int):
    rng = random.Random(880 + bits)
    n, p, q = generate_balanced_semiprime(bits, rng)
    res = schnorr_v2_factor(n, mode="parity_bkz", beta=10, timeout_s=15.0, seed=42)
    assert res["solved"] is True
    f = res["factor"]
    assert f in (p, q)
    assert verify_factorization(n, {f: 1, n // f: 1})
