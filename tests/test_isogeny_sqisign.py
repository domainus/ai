"""Comprehensive CPU-only pytest suite for Post-Wesolowski SQIsign cryptanalysis.

Verifies:
1. All 6 SQIsign Round 2 & v3.0 prime parameter sets (primality, p = 3 mod 4).
2. High-precision Dickman rho(u) (closed forms, integral identity, non-underflow)
   and Hildebrand-Tenenbaum finite-p saddle-point accuracy vs exact DP enumeration.
3. Classical, memory-capped (vOW vs Degree-Truncated Direct at 2^64/2^80/2^96 RAM),
   quantum (NIST MAXDEPTH=2^64 Grover vs QRAM-capped Tani), and dimension-2
   precomputation (Corte-Real Santos 2026/2808) + vOW complexity theorems.
4. Exact quaternion algebra B_{p,inf}, maximal order O_0 axioms, canonical HNF
   ideals, 4D/3D LLL + Fincke-Pohst, and Frobenius-symmetric 3D lattice theorem
   (det(G_3) = p/4 and delta_E <= (p/2)^(1/3)).
5. Exact Brillhart palindromic convergent identity, end-to-end SigningKLPT,
   5-line algebraic secret-ideal recovery from gamma + public K, and partial
   Cornacchia GCD/step-count leakage attacks (Models L1, L2, L3).
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
import sympy

from research.isogeny_sqisign.complexity import (
    analyze_dim2_precomputation_hybrid,
    estimate_delfs_galbraith_classical,
    estimate_delfs_galbraith_quantum,
    estimate_wesolowski_quantum_grover,
    estimate_wesolowski_quantum_tani,
    estimate_wesolowski_truncated_direct,
    estimate_wesolowski_unbounded,
    estimate_wesolowski_vow,
    find_critical_ram_threshold,
)
from research.isogeny_sqisign.cornacchia_klpt import (
    _enumerate_candidates_from_bit_lengths,
    _enumerate_candidates_with_missing_quotients,
    attack_signing_klpt_from_partial_leakage,
    cornacchia_solve_prime,
    measure_cornacchia_leakage_entropy,
    reconstruct_xy_from_half_quotients,
    recover_secret_ideal_from_gamma,
    run_signing_klpt,
)
from research.isogeny_sqisign.params import SQISIGN_PARAM_MAP, SQISIGN_PARAMS
from research.isogeny_sqisign.quaternion import (
    LeftO0Ideal,
    Quat,
    o0_basis,
    o0_gram_matrix_2x,
    sample_random_left_o0_ideal,
    shortest_frobenius_conjugate_degree,
)
from research.isogeny_sqisign.run_experiments import compute_gauss_kuzmin_scaling
from research.isogeny_sqisign.smoothness import (
    amortized_tree_step_cost,
    dickman_rho,
    dickman_rho_mpf,
    exact_dp_smooth_counts,
    ht_isogeny_tree_size,
    ht_psi_smooth,
    ht_sqrt_smooth_sum,
    log_dickman_rho,
    primes_up_to,
)


# ---------------------------------------------------------------------------
# 1. SQIsign Round 2 & v3.0 Parameter Verification
# ---------------------------------------------------------------------------

def test_all_six_sqisign_primes_valid() -> None:
    assert len(SQISIGN_PARAMS) == 6
    for param in SQISIGN_PARAMS:
        p = param.p
        assert p % 4 == 3, f"{param.key} must satisfy p = 3 mod 4"
        assert sympy.isprime(p), f"{param.key} is not prime!"
        assert abs(param.log2_p - math.log2(p)) < 1e-12
    # Round 2 Level V prime was demoted to Round 3 (v3.0) Level III
    assert SQISIGN_PARAM_MAP["r2_lvl5_p27500"].p == SQISIGN_PARAM_MAP["v3_lvl3_p500_27"].p
    # Strictly increasing bit lengths within v3.0
    assert (
        SQISIGN_PARAM_MAP["v3_lvl1_p324_3"].p
        < SQISIGN_PARAM_MAP["v3_lvl3_p500_27"].p
        < SQISIGN_PARAM_MAP["v3_lvl5_p664_17"].p
    )


# ---------------------------------------------------------------------------
# 2. Dickman rho(u) & Hildebrand-Tenenbaum Smoothness Verification
# ---------------------------------------------------------------------------

def test_dickman_rho_exact_identities() -> None:
    # Closed form on [0, 1] and [1, 2]
    assert dickman_rho(0.0) == 1.0
    assert dickman_rho(1.0) == 1.0
    for u in [1.25, 1.5, 1.75, 2.0]:
        assert abs(dickman_rho(u) - (1.0 - math.log(u))) < 1e-15

    # Exact integral on (2, 3]
    with mp.workdps(50):
        for u in [2.3, 2.7, 3.0]:
            exact = float(1 - mp.log(u) + mp.quad(lambda t: mp.log(t - 1) / t, [2, u]))
            assert abs(dickman_rho(u) - exact) < 1e-14

    # Delay-integral identity: u * rho(u) = int_{u-1}^{u} rho(t) dt at u = 5, 10, 20
    with mp.workdps(50):
        for u in [5, 10, 20]:
            lhs = mp.mpf(u) * dickman_rho_mpf(float(u))
            rhs = mp.quad(lambda t: dickman_rho_mpf(float(t)), [u - 1, u])
            rel_err = abs(lhs - rhs) / abs(lhs)
            assert float(rel_err) < 1e-14, f"Integral identity failed at u={u}: rel_err={rel_err}"

    # Strictly decreasing log_dickman_rho without underflow up to u = 50
    vals = [log_dickman_rho(float(u)) for u in [1, 2, 5, 10, 20, 35, 50]]
    assert all(math.isfinite(v) for v in vals)
    assert all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))


def test_ht_saddle_point_matches_exact_dp_and_beats_naive_dickman() -> None:
    for N, B in [(10**5, 31), (10**6, 53), (10**6, 101)]:
        dp = exact_dp_smooth_counts(N, B)
        lnN = math.log(N)
        u = lnN / math.log(B)

        ht_psi = math.exp(ht_psi_smooth(lnN, B).log_value)
        dick_psi = N * dickman_rho(u)
        ht_S = math.exp(ht_isogeny_tree_size(lnN, B).log_value)
        ht_H = math.exp(ht_sqrt_smooth_sum(lnN, B).log_value)
        cost = amortized_tree_step_cost(lnN, B)

        # HT matches exact DP within 5% for Psi, 2% for S(N,B), 3% for H_{1/2}
        assert abs(ht_psi / dp["psi_count"] - 1.0) < 0.05
        assert abs(ht_S / dp["tree_size"] - 1.0) < 0.02
        assert abs(ht_H / dp["sqrt_sum"] - 1.0) < 0.03
        # HT is strictly closer to exact DP than naive Dickman rho(u)
        assert abs(ht_psi - dp["psi_count"]) < abs(dick_psi - dp["psi_count"])
        # Decreasing-prime-order is >7x cheaper per node than increasing-prime-order
        assert cost["decreasing_order_muls"] * 7.0 < cost["increasing_order_muls"]
        assert abs(cost["decreasing_order_muls"] / dp["dec_order_avg_muls"] - 1.0) < 0.16


def test_binned_large_prime_compression_accuracy() -> None:
    """Verify log-binned Euler sums for B > 10,000 match exact unbinned sums to < 1e-5."""
    B = 100003
    ln_x = 120.0
    res_binned = ht_psi_smooth(ln_x, B)
    alpha = res_binned.saddle_sigma
    # Exact unbinned sum over all primes <= B
    primes = primes_up_to(B).astype(np.float64)
    lp = np.log(primes)
    exact_dphi = float(np.sum(lp / np.expm1(alpha * lp)) - ln_x)
    assert abs(exact_dphi) / ln_x < 1e-5


# ---------------------------------------------------------------------------
# 3. Objective 1 Complexity Theorems & Dim-2 Precomputation Test
# ---------------------------------------------------------------------------

def test_wesolowski_memory_tradeoffs_and_dominance_over_vow() -> None:
    for key in ["r2_lvl1_p5248", "v3_lvl1_p324_3", "v3_lvl3_p500_27", "v3_lvl5_p664_17"]:
        param = SQISIGN_PARAM_MAP[key]
        dg = estimate_delfs_galbraith_classical(param)
        unb = estimate_wesolowski_unbounded(param, model="ht", step_order="decreasing")
        assert unb.gates_log2 < dg.gates_log2 - 25.0

        trd64 = estimate_wesolowski_truncated_direct(param, 64.0, model="ht")
        trd80 = estimate_wesolowski_truncated_direct(param, 80.0, model="ht")
        trd96 = estimate_wesolowski_truncated_direct(param, 96.0, model="ht")
        vow64 = estimate_wesolowski_vow(param, 64.0, model="ht")
        vow80 = estimate_wesolowski_vow(param, 80.0, model="ht")
        vow96 = estimate_wesolowski_vow(param, 96.0, model="ht")

        # Monotonicity in RAM cap
        assert trd96.gates_log2 < trd80.gates_log2 < trd64.gates_log2
        assert vow96.gates_log2 < vow80.gates_log2 < vow64.gates_log2
        # Dominance Theorem: Degree-Truncated Direct strictly beats Mamah-style vOW
        assert trd64.gates_log2 < vow64.gates_log2 - 7.0
        assert trd80.gates_log2 < vow80.gates_log2 - 7.0
        assert trd96.gates_log2 < vow96.gates_log2 - 7.0
        # Degree-Truncated Direct beats Delfs-Galbraith even at 2^64 RAM across ALL levels!
        assert trd64.gates_log2 < dg.gates_log2 - 15.0


def test_mamah_reconciliation_and_v3_security_margins() -> None:
    # Mamah (2026/1821) reconciliation: at 2^64 RAM, vOW fails to beat DG on Level III & V
    for key in ["v3_lvl3_p500_27", "v3_lvl5_p664_17"]:
        param = SQISIGN_PARAM_MAP[key]
        dg = estimate_delfs_galbraith_classical(param)
        vow64 = estimate_wesolowski_vow(param, 64.0, model="ht")
        assert vow64.gates_log2 >= dg.gates_log2

    # Round 2 primes are ALL broken below NIST AES classical gate targets even at 2^64 RAM
    for key in ["r2_lvl1_p5248", "r2_lvl3_p65376", "r2_lvl5_p27500"]:
        param = SQISIGN_PARAM_MAP[key]
        trd64 = estimate_wesolowski_truncated_direct(param, 64.0, model="ht")
        assert trd64.gates_log2 < param.nist_target.aes_classical_gates_log2

    # Round 3 (v3.0) primes ALL remain above NIST AES classical gate targets up to 2^96 RAM
    for key in ["v3_lvl1_p324_3", "v3_lvl3_p500_27", "v3_lvl5_p664_17"]:
        param = SQISIGN_PARAM_MAP[key]
        trd96 = estimate_wesolowski_truncated_direct(param, 96.0, model="ht")
        assert trd96.gates_log2 > param.nist_target.aes_classical_gates_log2

    # Critical RAM threshold for p324_3 to drop below 2^143 AES-128 gates exceeds 2^100 bits
    crit_ram = find_critical_ram_threshold(SQISIGN_PARAM_MAP["v3_lvl1_p324_3"], model="ht")
    assert crit_ram is not None and crit_ram > 100.0


def test_quantum_maxdepth64_and_qram_models() -> None:
    p324 = SQISIGN_PARAM_MAP["v3_lvl1_p324_3"]
    dg_unb = estimate_delfs_galbraith_quantum(p324, maxdepth_log2=None, step_muls=12.0)
    dg_md64 = estimate_delfs_galbraith_quantum(p324, maxdepth_log2=64.0, step_muls=12.0)
    dg_real = estimate_delfs_galbraith_quantum(p324, maxdepth_log2=64.0, step_muls=50.0)
    dg_rad = estimate_delfs_galbraith_quantum(p324, maxdepth_log2=64.0, step_muls=0.7 * p324.log2_p)
    wgrov = estimate_wesolowski_quantum_grover(p324, maxdepth_log2=64.0, model="ht")
    tani_opt = estimate_wesolowski_quantum_tani(p324, 64.0, maxdepth_log2=64.0, qram_model="optimistic")
    tani_circ = estimate_wesolowski_quantum_tani(p324, None, maxdepth_log2=64.0, qram_model="circuit")

    # MAXDEPTH=2^64 adds substantial penalty over unbounded depth
    assert dg_md64.gates_log2 > dg_unb.gates_log2 + 30.0
    # Zero-QRAM Wesolowski-Grover does NOT beat Quantum Delfs-Galbraith
    assert wgrov.gates_log2 >= dg_md64.gates_log2
    # Realistic circuit-model QRAM is strictly worse than optimistic QRAM and DG
    assert tani_circ.gates_log2 > tani_opt.gates_log2 + 15.0
    assert tani_circ.gates_log2 > dg_md64.gates_log2
    # Step-cost monotonicity: radical 2-isogeny > torsion strategy > optimistic 12-mul lower bound,
    # with radical 2-isogeny DG exceeding NIST Level I quantum target (2^157)
    assert dg_md64.gates_log2 < dg_real.gates_log2 < dg_rad.gates_log2
    assert dg_rad.gates_log2 > p324.nist_target.aes_quantum_gates_maxdepth64_log2


def test_dim2_precomputation_2026_2808_does_not_erode_p324_3() -> None:
    p324 = SQISIGN_PARAM_MAP["v3_lvl1_p324_3"]
    for ram in [64.0, 80.0, 96.0]:
        h = analyze_dim2_precomputation_hybrid(p324, ram_cap_bits_log2=ram, model="ht")
        # Direct 2026/2808 is > 240 bits online (p^(3/4))
        assert h.dim2_online_per_instance_ops_log2 > 240.0
        # 1D Phi_N multipoint (p^(1/2)/M^(1/6)) is strictly worse than Degree-Truncated Wesolowski
        assert h.modpoly_online_gates_log2 > h.pure_trunc_direct_gates_log2 + 10.0
        # Hybrid optimal L = 1 (zero gain from Humbert/Phi_q precomputation)
        assert h.hybrid_best_L == 1
        assert not h.erodes_below_nist_level


# ---------------------------------------------------------------------------
# 4. Objective 2: Quaternion Algebra, Maximal Order O_0 & Frobenius 3D Lattice
# ---------------------------------------------------------------------------

def test_quaternion_algebra_and_maximal_order_o0_axioms() -> None:
    for p in [103, 251, 1019, 4099]:
        basis = o0_basis(p)
        # Closure under multiplication and integrality of trace & norm
        for e_r in basis:
            assert e_r.is_in_o0()
            assert e_r.trd().denominator == 1
            assert e_r.nrd().denominator == 1
            for e_s in basis:
                prod = e_r * e_s
                assert prod.is_in_o0()
                assert prod.nrd() == e_r.nrd() * e_s.nrd()
                # Roundtrip O_0 coordinates bijection
                coords = prod.to_o0_coords()
                assert coords is not None
                assert Quat.from_o0_coords(*coords, p) == prod
        # Exact maximal order discriminant: det(Trd(e_r * conj(e_s))) == p^2
        det_G = int(sympy.Matrix(o0_gram_matrix_2x(p)).det())
        assert det_G == p * p
        # Associativity check on non-commuting elements
        a, b, c = basis[1], basis[2], basis[3]
        assert (a * b) * c == a * (b * c)
        assert b * c != c * b


def test_frobenius_symmetric_3d_lattice_and_minkowski_bound() -> None:
    rng = np.random.default_rng(777)
    for p in [251, 1019, 4099]:
        bound = (p / 2.0) ** (1.0 / 3.0)
        for k in range(15):
            ell = int(sympy.nextprime(int(p * 1.3 + k * 22)))
            I = sample_random_left_o0_ideal(p, ell, rng)
            assert I.norm == ell
            dE, det3, beta = shortest_frobenius_conjugate_degree(I)
            # Exact 3D Gram determinant det(G_3) == p / 4
            assert det3 == Fraction(p, 4)
            # Trace zero and exact norm p * delta_E
            assert beta.trd() == 0
            assert beta.nrd() == Fraction(p * dE, 1)
            # Aubry-Oyono-Vincent / Wesolowski Minkowski bound
            assert 1 <= dE <= bound + 1e-9


# ---------------------------------------------------------------------------
# 5. Objective 2: Cornacchia Palindromic Identity, SigningKLPT & Secret Recovery
# ---------------------------------------------------------------------------

def test_brillhart_palindromic_convergent_identity() -> None:
    count = 0
    q = 5
    while count < 60:
        if (q & 3) == 1 and sympy.isprime(q):
            tr = cornacchia_solve_prime(q)
            assert tr is not None
            assert tr.x * tr.x + tr.y * tr.y == q
            rx, ry, rM, rr0 = reconstruct_xy_from_half_quotients(tr.full_half_quotients)
            assert (rx, ry, rM, rr0) == (tr.x, tr.y, tr.M_prime, tr.r0)
            count += 1
        q += 4


def test_live_signing_klpt_and_partial_cornacchia_recovery() -> None:
    rng = np.random.default_rng(2026)
    for p, nj_hint in [(251, 37), (1019, 103), (4099, 211), (10007, 331)]:
        N_J = int(sympy.nextprime(nj_hint))
        J = sample_random_left_o0_ideal(p, N_J, rng)
        inst = run_signing_klpt(p, J, rng, e0_slack_bits=8, e1_slack_bits=8)

        # Verify KLPT invariants
        assert inst.secret_ideal_J.contains(inst.beta)
        assert inst.public_response_ideal_K.norm == (1 << (inst.e0 + inst.e1))
        assert inst.gamma.nrd_int() == N_J * (1 << inst.e0)
        assert inst.mu.nrd_int() == (1 << inst.e1)

        # 5-line exact algebraic recovery from ONLY gamma + public K (without mu!)
        direct_cands = recover_secret_ideal_from_gamma(
            inst.public_response_ideal_K, inst.gamma, inst.e0, inst.e1
        )
        assert 1 <= len(direct_cands) <= 2
        assert J in direct_cands

        # Model L1: step count s + quotient bit-lengths b_1..b_s ONLY
        tr = inst.rep_int_result.trace
        zt_rad = max(20, abs(inst.rep_int_result.z) + 4, abs(inst.rep_int_result.t) + 4)
        xy_L1 = _enumerate_candidates_from_bit_lengths(
            tr.bit_lengths_loop, q_final_max=max(8, tr.q_final + 2)
        )
        rep_L1 = attack_signing_klpt_from_partial_leakage(inst, xy_L1, "L1", zt_radius=zt_rad)
        assert rep_L1.exact_secret_recovered is True
        assert rep_L1.recovered_gamma_exact is True
        assert rep_L1.recovered_ideals_count <= 2

        # Model L2: 2 missing quotients + unknown q_final
        miss = [0, tr.step_count_s - 1] if tr.step_count_s >= 2 else [0]
        xy_L2 = _enumerate_candidates_with_missing_quotients(
            tr.quotients_loop,
            miss,
            q_max_missing=max(12, max(tr.quotients_loop) + 1),
            q_final_max=max(8, tr.q_final + 2),
        )
        rep_L2 = attack_signing_klpt_from_partial_leakage(inst, xy_L2, "L2", zt_radius=zt_rad)
        assert rep_L2.exact_secret_recovered is True


def test_entropy_leakage_and_gauss_kuzmin_scaling() -> None:
    ent = measure_cornacchia_leakage_entropy(M_bits=18, n_primes=800, seed=99)
    assert ent["I_step_count_bits"] > 1.5
    assert ent["fraction_entropy_leaked_by_bit_lengths"] > 0.85
    assert abs(ent["empirical_frac_q_eq_1"] - ent["gauss_kuzmin_theory_q_eq_1"]) < 0.08

    gk = compute_gauss_kuzmin_scaling()
    assert 0.28 < gk["levy_half_steps_per_bit_M"] < 0.30
    assert 0.64 < gk["fraction_step_entropy_leaked_by_bitlen"] < 0.66
    # Model L1 remaining entropy on p324_3 (M' ~ 332 bits) drops below 128 bits (~116.8b),
    # and adding 1-bit LSB parity (binary-GCD) collapses it below 75 bits (~69b)!
    assert gk["projected_L1_search_bits_p324_3_M332"] < 128.0
    assert gk["projected_L1_plus_lsb_search_bits_p324_3_M332"] < 80.0


# ---------------------------------------------------------------------------
# 6. Generated JSON Results Integrity Check
# ---------------------------------------------------------------------------

def test_generated_json_results_consistent() -> None:
    root = Path(__file__).resolve().parents[1]
    comp_path = root / "results" / "isogeny_sqisign_complexity.json"
    klpt_path = root / "results" / "isogeny_sqisign_quaternion_klpt.json"
    if not comp_path.exists() or not klpt_path.exists():
        pytest.skip("Run `python -m research.isogeny_sqisign.run_experiments` first")

    comp = json.loads(comp_path.read_text())
    klpt = json.loads(klpt_path.read_text())
    assert len(comp["parameter_sweep"]) == 6
    assert len(comp["smoothness_dp_validation"]) == 5
    for row in klpt["frobenius_3d_lattice_verification"]:
        assert row["det_G_O0_equals_p2"] is True
        assert row["all_det_G3_equals_p_over_4"] is True
        assert row["all_satisfy_bound"] is True
    assert klpt["multi_key_benchmark"]["direct_gamma_recovery_rate"] == 1.0
    assert klpt["multi_key_benchmark"]["L1_bitlength_recovery_rate"] >= 0.90
