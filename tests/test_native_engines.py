"""Verification tests for C99+GMP BKZ-beta and Multi-Modular CRT Bivariate Resultant."""

from __future__ import annotations

import math
import random
import time

import pytest
import sympy
from sympy.polys.euclidtools import dmp_resultant
from sympy.polys.rings import ring

from research.factoring.boneh_durfee import (
    boneh_durfee_factor,
    build_unravelled_basis,
    generate_small_d_rsa,
    poly_xy_from_u,
)
from research.factoring.lll_bigint import lll_reduce_fast
from research.factoring.native_lll import NATIVE_LLL_AVAILABLE, bkz_gmp_c, lll_gmp_c
from research.factoring.native_resultant import NATIVE_RESULTANT_AVAILABLE, resultant_y_c


def _sympy_resultant_y(pa: dict[tuple[int, int], int], pb: dict[tuple[int, int], int]) -> list[int]:
    ryx, _, _ = ring("y,x", sympy.ZZ)
    da = ryx.from_dict({(cy, bx): sympy.ZZ(v) for (bx, cy), v in pa.items() if v != 0}).to_dense()
    db = ryx.from_dict({(cy, bx): sympy.ZZ(v) for (bx, cy), v in pb.items() if v != 0}).to_dense()
    rd = dmp_resultant(da, db, 1, sympy.ZZ)
    if not rd:
        return []
    out = [int(c) for c in reversed(rd)]
    while out and out[-1] == 0:
        out.pop()
    return out


def test_bkz_preserves_lattice_and_beats_or_matches_lll():
    assert NATIVE_LLL_AVAILABLE is True
    rng = random.Random(2026)

    # Hard subset-sum / knapsack style lattice of dim 28 where BKZ improves short vector
    dim = 28
    weights = [rng.randint(1 << 28, 1 << 32) for _ in range(dim - 1)]
    sol = [rng.choice([0, 1]) for _ in range(dim - 1)]
    target = sum(w * s for w, s in zip(weights, sol))
    scale = 100
    basis = []
    for i, w in enumerate(weights):
        row = [0] * (dim + 1)
        row[i] = 2
        row[-1] = scale * w
        basis.append(row)
    t_row = [1] * (dim - 1) + [1, scale * target]
    basis.append(t_row)

    red_lll = lll_gmp_c(basis, delta=0.99)
    red_bkz = bkz_gmp_c(basis, beta=12, max_tours=4, delta=0.99)

    n_lll = sum(v * v for v in red_lll[0])
    n_bkz = sum(v * v for v in red_bkz[0])
    assert n_bkz <= n_lll

    # Exact square lattice determinant & integer span check
    sq_dim = 18
    sq_basis = [[rng.randint(-40, 40) for _ in range(sq_dim)] for _ in range(sq_dim)]
    sq_red = bkz_gmp_c(sq_basis, beta=12, max_tours=3)
    det_in = abs(int(sympy.Matrix(sq_basis).det()))
    det_out = abs(int(sympy.Matrix(sq_red).det()))
    assert det_in == det_out
    assert det_in > 0

    # Verify unimodular integer combinability: B_in^{-1} * B_out is integer (when det != 0)
    # Equivalently, sq_basis.solve(sq_red.T) == exact integer matrix
    m_in = sympy.Matrix(sq_basis).T
    m_out = sympy.Matrix(sq_red).T
    unimod = m_in.LUsolve(m_out)
    for val in unimod:
        assert val.is_Integer


def test_crt_resultant_exact_parity_edge_cases_and_bigints():
    assert NATIVE_RESULTANT_AVAILABLE is True

    # 1. Degree drop at x=0, common factor, univariate x
    test_pairs = [
        ({(1, 2): 3, (0, 1): -5, (2, 0): 7}, {(1, 1): 2, (0, 0): -11}),
        ({(0, 2): 1, (1, 1): 3, (0, 1): 2, (1, 0): 6}, {(0, 1): 1, (1, 0): 3}),
        ({(2, 0): 5, (0, 0): -3}, {(1, 2): 7, (0, 1): 4, (2, 0): -1}),
        ({(0, 0): -7, (3, 0): 19}, {(2, 0): 4, (0, 0): 11}),
    ]
    rng = random.Random(99)
    for _ in range(4):
        pa = {(rng.randint(0, 4), rng.randint(0, 4)): rng.randint(-10**18, 10**18) for _ in range(10)}
        pb = {(rng.randint(0, 4), rng.randint(0, 4)): rng.randint(-10**18, 10**18) for _ in range(10)}
        test_pairs.append((pa, pb))

    for pa, pb in test_pairs:
        assert resultant_y_c(pa, pb) == _sympy_resultant_y(pa, pb)

    # 2. Giant 2500-bit Boneh-Durfee m=5 bivariate resultant bit-exact check
    rsa = generate_small_d_rsa(512, 0.265, random.Random(101))
    b = build_unravelled_basis(rsa["n"], rsa["e"], 0.265, 5, [3, 5])
    red = lll_reduce_fast(b["rows"], delta=0.99)
    qp0 = poly_xy_from_u({b["monoms"][c]: red[0][c] // b["scales"][c] for c in range(b["dim"]) if red[0][c]})
    qp1 = poly_xy_from_u({b["monoms"][c]: red[1][c] // b["scales"][c] for c in range(b["dim"]) if red[1][c]})
    assert resultant_y_c(qp0, qp1) == _sympy_resultant_y(qp0, qp1)


def test_boneh_durfee_native_resultant_speedup_and_bkz():
    rsa_512 = generate_small_d_rsa(512, 0.265, random.Random(303))
    r_sym = boneh_durfee_factor(
        rsa_512["n"], rsa_512["e"], 0.265, m=5, k_mins=[3, 5], use_native_resultant=False
    )
    r_nat = boneh_durfee_factor(
        rsa_512["n"], rsa_512["e"], 0.265, m=5, k_mins=[3, 5], use_native_resultant=True
    )
    assert r_sym["solved"] and r_nat["solved"]
    assert r_nat["factor"] == r_sym["factor"]
    assert r_nat["t_res_ms"] < r_sym["t_res_ms"] * 0.25

    rsa_2048 = generate_small_d_rsa(2048, 0.260, random.Random(2048))
    r_2048 = boneh_durfee_factor(
        rsa_2048["n"], rsa_2048["e"], 0.260, m=4, k_mins=[3], use_native_resultant=True
    )
    assert r_2048["solved"] is True
    assert r_2048["factor"] in (rsa_2048["p"], rsa_2048["q"])
