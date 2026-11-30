"""Pytest verification suite for Objective 1: HAWK-n Galois-involution /
tau-cocycle lattice isometry and end-to-end key recovery (n = 8, 16, 32).
"""

import numpy as np
import pytest

from research.algebraic_lattice.cocycle_reduction import (
    hawk_recover_key_from_public_Q,
    verify_hawk_isometry,
)
from research.algebraic_lattice.cyclotomic import get_ring
from research.algebraic_lattice.lattice_algos import (
    ducas_block_reduction,
    enumerate_short_vectors_gram,
)


@pytest.mark.parametrize("n", [8, 16, 32])
def test_hawk_cocycle_exact_isometry(n: int) -> None:
    """Verify public tau-cocycle lattice is exactly isometric to Z^{n/2+1} (+) sqrt(2) Z^{n/2-1}."""
    res = verify_hawk_isometry(n, seed=100 + n, steps=2)
    assert res["rank"] == n
    assert res["unit_dirs"] == n // 2 + 1
    assert res["sqrt2_dirs"] == n // 2 - 1
    assert res["det_norm"] == 2 ** (n // 2 - 1)
    assert abs(res["isometry_unimodular_det"]) == 1


@pytest.mark.parametrize("n", [8, 16])
def test_hawk_shortest_vector_count_exact(n: int) -> None:
    """Verify exact kissing/shortest vector count of L_tau: n/2 + 1 pairs of norm 1
    (raw norm^2 = 2n), ALL of which are valid symplectic tau-cocycles."""
    res = verify_hawk_isometry(n, seed=200 + n, steps=2)
    coc = res["cocycle"]
    ring = get_ring(2 * n)
    tau = ring.galois_matrix(n + 1)
    Q = res["Q"]
    tauQ = ring.mat_gal(Q, tau)

    # Enumerate all vectors of normalized norm^2 <= 1 (raw norm^2 <= 2n)
    short_vecs = enumerate_short_vectors_gram(coc.gram_raw, bound_sq=float(2 * n))
    assert len(short_vecs) == n // 2 + 1

    diag_count = 0
    offdiag_count = 0
    for c_vec, nsq in short_vecs:
        assert abs(nsq - 2 * n) < 1e-6
        X = ring.unpack_mat2(coc.basis @ c_vec)
        # Every shortest vector satisfies X * tau(X) = I_2 and X^* Q X = tau(Q)
        prod = ring.mat_mul(X, ring.mat_gal(X, tau))
        assert np.array_equal(prod[0][0], ring.one())
        assert np.array_equal(prod[0][1], ring.zero())
        assert np.array_equal(prod[1][0], ring.zero())
        assert np.array_equal(prod[1][1], ring.one())
        q_check = ring.mat_mul(ring.mat_mul(ring.mat_star(X), Q), X)
        for i in range(2):
            for j in range(2):
                assert np.array_equal(q_check[i][j], tauQ[i][j])
        # Check secret Y = B X tau(B)^{-1}
        Y = ring.mat_mul(ring.mat_mul(res["B"], X), ring.mat_adj(ring.mat_gal(res["B"], tau)))
        if np.array_equal(Y[0][1], ring.zero()):
            diag_count += 1
        else:
            offdiag_count += 1

    # Exactly 1 diagonal pair (+/- I_2) and n/2 off-diagonal pairs (Y_j)
    assert diag_count == 1
    assert offdiag_count == n // 2


@pytest.mark.parametrize("n", [8, 16, 32])
def test_hawk_end_to_end_key_recovery(n: int) -> None:
    """Verify full end-to-end HAWK-n key recovery from public Q alone using SVP dim <= n/2 + 1."""
    res = verify_hawk_isometry(n, seed=300 + n, steps=2)
    ring = get_ring(2 * n)
    rec = hawk_recover_key_from_public_Q(ring, res["Q"], use_ducas=True)
    assert rec["max_svp_dim"] <= n // 2 + 1
    assert rec["case"] in ("A_diagonal_Y_pm_I", "B_offdiag_Y_j")
    # Equivalent secret key B_recovered satisfies B^* B == Q and det(B) == 1
    Q_rec = ring.public_gram(rec["B_recovered"])
    assert np.array_equal(ring.mat_det(rec["B_recovered"]), ring.one())
    for i in range(2):
        for j in range(2):
            assert np.array_equal(Q_rec[i][j], res["Q"][i][j])


def test_hawk_scrambled_ducas_contraction_stress() -> None:
    """Adversarial stress test: unimodularly scramble L_tau with NO initial LLL and verify
    Ducas alternating primal/dual SVP (dim <= n/2 + 1) strictly contracts det(Lambda_{n/2})^2."""
    n = 8
    res = verify_hawk_isometry(n, seed=999, steps=3)
    G_orig = res["cocycle"].gram_raw
    rng = np.random.default_rng(777)
    U = np.eye(n, dtype=object)
    for _ in range(30):
        i, j = rng.choice(n, size=2, replace=False)
        U[:, i] = U[:, i] + int(rng.choice([-2, -1, 1, 2])) * U[:, j]
    G_scr = U.T @ G_orig @ U
    trace = ducas_block_reduction(G_scr, k=n // 2, target_norm_sq=float(2 * n), initial_lll=False)
    assert trace.max_svp_dim == n // 2 + 1
    assert abs(trace.found_norm_sq - 2 * n) < 1e-6
    for ratio in trace.contraction_ratios:
        assert ratio <= (n / 2) / (n / 2 + 1) + 1e-6
