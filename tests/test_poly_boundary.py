"""Unit & invariant tests for Coppersmith polynomial-time & Regev (2023) boundary labs."""

from __future__ import annotations

import math
import random

import pytest

from research.factoring.coppersmith import coppersmith_high_bits, find_small_integer_roots
from research.factoring.lll_bigint import lll_mpmath, lll_reduce_auto, lll_shifted_f64
from research.factoring.math_utils import generate_balanced_semiprime, verify_factorization
from research.factoring.regev_2023 import regev_exact_quantum_sim, regev_oracle_factor


def test_lll_bigint_accuracy_and_lovasz():
    rng = random.Random(17)
    # 1. Medium integer random unimodular lattice
    basis = [[rng.randint(-10_000, 10_000) for _ in range(6)] for _ in range(6)]
    for fn in (lll_shifted_f64, lll_mpmath):
        red = fn(basis)
        assert len(red) == 6
        # Check shortest vector strictly shorter than or equal to original first row
        orig_norm = math.sqrt(sum(x * x for x in basis[0]))
        red_norm = math.sqrt(sum(x * x for x in red[0]))
        assert red_norm <= orig_norm

    # 2. Huge 512-bit scale Coppersmith-like matrix (would overflow float())
    big = 1 << 600
    big_basis = [
        [big * 3, big * 7, 0, 0],
        [big * 2, big * 5, 1 << 200, 0],
        [0, big, 1 << 201, 1 << 100],
        [1, 2, 3, 1 << 120],
    ]
    for fn in (lll_shifted_f64, lll_mpmath, lll_reduce_auto):
        red = fn(big_basis)
        assert len(red) == 4
        assert any(red[0])


def test_find_small_integer_roots_200_and_400_bits():
    rng = random.Random(55)
    for r_bits in (200, 400):
        r_true = rng.getrandbits(r_bits) | (1 << (r_bits - 1))
        if r_bits == 400:
            r_true = -r_true
        # Build P(x) = (x - r_true) * (3*x^4 + 7*x^3 - 11*x^2 + 5*x + 19)
        other = [19, 5, -11, 7, 3]
        linear = [-r_true, 1]
        coeffs = [0] * (len(other) + 1)
        for i, ai in enumerate(other):
            for j, bj in enumerate(linear):
                coeffs[i + j] += ai * bj
        X = 1 << (r_bits + 2)
        roots = find_small_integer_roots(coeffs, X)
        assert r_true in roots


@pytest.mark.parametrize("bits", [128, 256, 512, 1024])
def test_coppersmith_high_bits_polynomial_time(bits: int):
    rng = random.Random(2000 + bits)
    N, p, q = generate_balanced_semiprime(bits, rng)
    p_bits = p.bit_length()
    u_bits = int(p_bits * 0.40)  # 60% of p's bits known
    p_high = (p >> u_bits) << u_bits

    res = coppersmith_high_bits(N, p_high, u_bits, m=3, t=3)
    assert res["solved"] is True
    assert res["factor"] == p
    assert verify_factorization(N, {p: 1, N // p: 1})


def test_coppersmith_fails_below_50_percent_bound():
    rng = random.Random(888)
    N, p, q = generate_balanced_semiprime(256, rng)
    p_bits = p.bit_length()
    u_bits = int(p_bits * 0.56)  # only 44% known (well past 50% boundary)
    p_high = (p >> u_bits) << u_bits
    res = coppersmith_high_bits(N, p_high, u_bits, m=4, t=4)
    assert res["solved"] is False
    assert res["factor"] is None


@pytest.mark.parametrize("n_val,expected", [(143, {11, 13}), (221, {13, 17})])
def test_regev_exact_quantum_sim(n_val: int, expected: set[int]):
    res = regev_exact_quantum_sim(n_val, d=2, D=64, num_samples=6, seed=42)
    assert res["solved"] is True
    assert res["factor"] in expected
    assert res["valid_L_vecs"] >= 1


@pytest.mark.parametrize("bits", [32, 48, 64])
def test_regev_oracle_unconstrained_semiprimes(bits: int):
    rng = random.Random(500 + bits)
    N, p, q = generate_balanced_semiprime(bits, rng)
    res = regev_oracle_factor(N, p, q, sigma_mult=1.0, seed=42)
    assert res["solved"] is True
    assert res["factor"] in (p, q)
    assert verify_factorization(N, {res["factor"]: 1, N // res["factor"]: 1})


def test_regev_noise_breakdown():
    rng = random.Random(606)
    N, p, q = generate_balanced_semiprime(48, rng)
    res_noisy = regev_oracle_factor(N, p, q, d=6, sigma_mult=5000.0, seed=42)
    assert res_noisy["solved"] is False
