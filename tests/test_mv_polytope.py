"""Unit and live-factoring verification tests for multivariate Coppersmith polytope discovery."""

from __future__ import annotations

import math

from research.factoring.math_utils import verify_factorization
from research.factoring.mv_frontiers import (
    common_prime_mixed_gm_factor,
    common_prime_mixed_gm_lp_bound,
    common_prime_wiener_factor,
    crt_rsa_3d_pke_lp_bound,
    crt_rsa_bm_linear_factor,
    crt_rsa_modp_lp_bound,
    crt_rsa_tightness_audit,
    generate_common_prime_rsa,
    generate_crt_rsa,
    generate_multipower_rsa,
    make_centered_p_approx,
    multipower_3d_pke_factor,
    multipower_3d_pke_lp_bound,
    multipower_may_1var_factor,
    multipower_mixed_lp_bound,
    multipower_mixed_pq_factor,
    multipower_wiener_factor,
)
from research.factoring.mv_polytope import (
    evaluate_subset_gram_slack,
    int_pow_frac,
    mv_schur_gram_search,
    poly_mul_mv,
    poly_pow_mv,
    unimodular_tril_prereduce,
)
from research.factoring.native_lll import lll_gmp_c


def test_tight_aggregated_lp_blocks_fractional_split() -> None:
    audit = crt_rsa_tightness_audit()
    assert audit["naive_feasible_at_probe"] is True
    assert audit["naive_has_fractional_split"] is True
    assert audit["tight_feasible_at_probe"] is False
    assert audit["false_gap_eliminated"] > 0.30


def test_unimodular_tril_prereduce_preserves_lattice() -> None:
    basis = [
        [97, 0, 0, 0],
        [4123, 31, 0, 0],
        [-91234, 811, 19, 0],
        [1234567, -4321, 99, 13],
    ]
    pre = unimodular_tril_prereduce(basis)
    # Diagonals (and hence determinant) must be strictly preserved
    assert [pre[i][i] for i in range(4)] == [basis[i][i] for i in range(4)]
    for i in range(1, 4):
        for j in range(i):
            assert abs(pre[i][j]) <= abs(pre[j][j]) // 2


def test_c_lll_upgraded_speed_and_exactness() -> None:
    inst = generate_multipower_rsa(bits=256, r=2, delta=0.20, seed=101)
    n, e = inst["n"], inst["e"]
    lp = multipower_mixed_lp_bound(2, 8, 3)
    active = lp["active_monoms"]
    d0 = pow(e, -1, n)
    x_bound = int_pow_frac(n, 0.205)
    u_bound = int_pow_frac(n, 0.205 + 2.0 / 3.0)
    g1 = {(1, 0): 1, (0, 0): -d0}
    g2 = {(0, 1): 1, (1, 0): e, (0, 0): -1}
    g1p = [poly_pow_mv(g1, a, 2) for a in range(max(a for a, _ in active) + 1)]
    g2p = [poly_pow_mv(g2, b, 2) for b in range(max(b for _, b in active) + 1)]
    col_idx = {v: i for i, v in enumerate(active)}
    basis = []
    for a, b, cn in lp["shift_meta"]:
        row = [0] * len(active)
        sn = pow(n, cn)
        for (ca, cb), coeff in poly_mul_mv(g1p[a], g2p[b]).items():
            row[col_idx[(ca, cb)]] = coeff * sn * pow(x_bound, ca) * pow(u_bound, cb)
        basis.append(row)
    pre = unimodular_tril_prereduce(basis)
    red = lll_gmp_c(pre, delta=0.99)
    assert len(red) == len(basis)
    nrm0 = sum(v * v for v in red[0])
    assert 0 < nrm0 < sum(v * v for v in pre[0])


def test_multipower_lp_beats_may_ceiling() -> None:
    may_limit = 2.0 / 9.0
    lp_14 = multipower_mixed_lp_bound(2, 14, 5)
    lp_24 = multipower_mixed_lp_bound(2, 24, 8)
    assert lp_14["delta_max"] > may_limit + 0.002
    assert lp_24["delta_max"] > 0.235
    assert lp_14["may_1var_asymptotic"] == lp_24["may_1var_asymptotic"]


def test_multipower_live_factor_above_may_ceiling() -> None:
    inst = generate_multipower_rsa(bits=512, r=2, delta=0.224, seed=5001)
    n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
    assert inst["delta_actual"] > 2.0 / 9.0

    wiener = multipower_wiener_factor(n, e, r=2)
    may_1var = multipower_may_1var_factor(n, e, r=2, delta_target=0.224, tp=14)
    mixed = multipower_mixed_pq_factor(n, e, r=2, delta_target=0.224, tp=14, tq=5)

    assert wiener["solved"] is False
    assert may_1var["solved"] is False
    assert mixed["solved"] is True
    assert mixed["factors"] == {p: 2, q: 1}
    assert verify_factorization(n, mixed["factors"])


def test_multipower_r3_live_factor() -> None:
    inst = generate_multipower_rsa(bits=384, r=3, delta=0.295, seed=5001)
    n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
    wiener = multipower_wiener_factor(n, e, r=3)
    res = multipower_mixed_pq_factor(n, e, r=3, delta_target=0.295, tp=24, tq=2)

    assert wiener["solved"] is False
    assert res["solved"] is True
    assert res["factors"] == {p: 3, q: 1}
    assert verify_factorization(n, res["factors"])


def test_multipower_3d_double_impossible_zone_live_factor() -> None:
    lp_3d = multipower_3d_pke_lp_bound(10, 2, 0.20)
    assert lp_3d["delta_max"] > 2.0 / 9.0 + 0.005

    inst = generate_multipower_rsa(bits=384, r=2, delta=0.226, seed=5001)
    n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
    p_approx, z_half = make_centered_p_approx(p, beta=0.30)
    res = multipower_3d_pke_factor(n, e, p_approx, z_half, beta=0.30, delta_target=0.226, tp=6, tq=0)
    assert res["solved"] is True
    assert res["factors"] == {p: 2, q: 1}
    assert verify_factorization(n, res["factors"])


def test_common_prime_lp_breaks_safe_valley() -> None:
    lp = common_prime_mixed_gm_lp_bound(0.30, 12, 12)
    assert lp["wiener_asymptotic"] == 0.10
    assert lp["modg_1var_asymptotic"] == 0.09
    assert lp["delta_max"] > 0.175


def test_common_prime_live_factor_in_safe_valley() -> None:
    inst = generate_common_prime_rsa(bits=512, gamma=0.30, delta=0.145, seed=5001)
    n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
    wiener = common_prime_wiener_factor(n, e)
    res = common_prime_mixed_gm_factor(n, e, gamma=0.30, delta_target=0.145, tg=3, tm=3)

    assert wiener["solved"] is False
    assert res["solved"] is True
    assert res["factors"] == {p: 1, q: 1}
    assert verify_factorization(n, res["factors"])


def test_crt_rsa_bleichenbacher_may_live_factor() -> None:
    inst = generate_crt_rsa(bits=512, alpha=0.65, delta=0.115, seed=5001)
    n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
    res = crt_rsa_bm_linear_factor(n, e, alpha=0.65, delta_target=0.115)
    assert res["solved"] is True
    assert res["factors"] == {p: 1, q: 1}
    assert verify_factorization(n, res["factors"])

    modp = crt_rsa_modp_lp_bound(0.65, m=5)
    modp_8 = crt_rsa_modp_lp_bound(0.65, m=8)
    pke3 = crt_rsa_3d_pke_lp_bound(0.65, 0.45, m=5)
    assert 0.02 < modp_8["delta_max"] < modp_8["bm_linear"]
    assert pke3["delta_max"] >= modp["delta_max"] - 1e-6


def test_mv_schur_gram_search_exact() -> None:
    inst = generate_multipower_rsa(bits=256, r=2, delta=0.20, seed=77)
    n, e = inst["n"], inst["e"]
    tp, tq = 8, 3
    lp = multipower_mixed_lp_bound(2, tp, tq)
    lp_active = set(lp["active_monoms"])

    pool_nodes = sorted(
        {(a, b) for a in range(tp + 2) for b in range(tq + 2) if a + b <= tp + 1},
        key=lambda v: (v[0] + v[1], v[1]),
    )
    d0 = pow(e, -1, n)
    x_bound = int_pow_frac(n, 0.20)
    u_bound = int_pow_frac(n, 0.20 + 2.0 / 3.0)
    g1 = {(1, 0): 1, (0, 0): -d0}
    g2 = {(0, 1): 1, (1, 0): e, (0, 0): -1}
    g1p = [poly_pow_mv(g1, a, 2) for a in range(max(a for a, _ in pool_nodes) + 1)]
    g2p = [poly_pow_mv(g2, b, 2) for b in range(max(b for _, b in pool_nodes) + 1)]
    col_idx = {v: i for i, v in enumerate(pool_nodes)}
    rows = []
    for a, b in pool_nodes:
        cn = max(0, tq - b, math.ceil((tp - a - 2 * b) / 2))
        row = [0] * len(pool_nodes)
        sn = pow(n, cn)
        for (ca, cb), coeff in poly_mul_mv(g1p[a], g2p[b]).items():
            if (ca, cb) in col_idx:
                row[col_idx[(ca, cb)]] = coeff * sn * pow(x_bound, ca) * pow(u_bound, cb)
        rows.append(row)

    core = [i for i, v in enumerate(pool_nodes) if v[0] + v[1] <= 3]
    cand = [i for i, v in enumerate(pool_nodes) if v[0] + v[1] > 3]
    target_w = (tp / 3.0 + tq / 3.0) * math.log2(n)
    lp_indices = [i for i, v in enumerate(pool_nodes) if v in lp_active]
    lp_eval = evaluate_subset_gram_slack(rows, lp_indices, target_w, n.bit_length())
    schur = mv_schur_gram_search(rows, core, cand, target_w, n.bit_length(), n_steps=80, seed=42)

    assert lp_eval["n_rows"] == len(lp_active)
    assert lp_eval["finite_slack"] > -0.2
    assert schur["n_rows"] > len(core)
    assert schur["gram_finite_slack"] >= lp_eval["finite_slack"] - 0.05
