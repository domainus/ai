"""Adversarial-hardened verification test suite for Low-Memory Classical Lattice Sieving Advances.

Tests all 5 symbolic theorems, exact finite-alpha Lovett spherical-harmonic FMM bounds,
sublinear-degree impossibility, exact KKT global optimality of gamma_a = +1,
batched-RPC memory/streaming invariants, quantum reproduction checks, and all 3
empirical verification experiments.
"""

from __future__ import annotations
import math

from research.lattice_cryptanalysis.fmm_sieve_analysis import (
    OMEGA_PROVEN,
    OMEGA_NINE_FOURTHS,
    OMEGA_TWO,
    check_asymptotic_fmm_threshold,
    fmm_lsf_anns_exact,
    exact_gegenbauer_Z,
    log2_Z2_harmonic_per_d,
    exact_sphere_moment_log2_per_d,
)
from research.lattice_cryptanalysis.symbolic_proofs import (
    verify_theorem1_symbolic,
    verify_theorem2_symbolic,
    verify_theorem3_symbolic,
    verify_theorem4_symbolic,
    compute_full_classical_frontier,
)
from research.lattice_cryptanalysis.unified_ksieve_optimizer import (
    evaluate_4quantum_general,
)
from research.lattice_cryptanalysis.global_frontier_optimizer import (
    quantum_grover_bdgl_sym,
)
from research.lattice_cryptanalysis.empirical_verification import (
    experiment1_filter_geometry,
    experiment2_harmonic_fmm_variance,
    experiment3_end_to_end_lattice_svp,
)


def test_theorem1_asymptotic_threshold_and_finite_alpha_impossibility():
    t1 = verify_theorem1_symbolic()
    assert t1["omega_threshold_at_rho_half"] == "9/4"
    assert abs(t1["rho_crit_at_proven_omega"] - 0.3607442109) < 1e-6
    assert abs(t1["rho_crit_at_9_4"] - 0.5) < 1e-12
    assert t1["gegenbauer_d1000_check"]["abs_err"] < 5e-4
    assert t1["sublinear_moment_impossibility_check"]["linear_degree_mandatory"] is True

    # Verify sublinear degree t = o(d) cannot suppress E[<x,y>^{2t}] to 2^{-2gd}:
    g = 0.02
    for d in (2000, 10000, 100000):
        t = 2 * math.ceil(g * d / math.log2(d))
        assert exact_sphere_moment_log2_per_d(d, t) > -2.0 * g

    # Verify exact Gegenbauer saddle-point matches recurrence at d = 1000:
    for rho, tau in [(0.25, 0.01), (1.0 / 3.0, 0.02), (0.5, 0.02)]:
        z = exact_gegenbauer_Z(1000, int(round(tau * 1000)), rho)
        assert abs(2.0 * math.log2(abs(z)) / 1000.0 - log2_Z2_harmonic_per_d(tau, rho)) < 5e-4

    # Verify Gao-Hu threshold on 2-sieve (rho = 0.5): fails at 2.371339 and 9/4, succeeds at 2.0:
    lam2 = 0.5 * math.log2(4.0 / 3.0)
    assert check_asymptotic_fmm_threshold(lam2, 0.5, OMEGA_PROVEN)["exists_strict_improvement"] is False
    assert check_asymptotic_fmm_threshold(lam2, 0.5, OMEGA_NINE_FOURTHS)["exists_strict_improvement"] is False
    assert check_asymptotic_fmm_threshold(lam2, 0.5, OMEGA_TWO)["exists_strict_improvement"] is True
    r2_om2 = fmm_lsf_anns_exact(lam2, 0.5, OMEGA_TWO)
    assert r2_om2["beats_bdgl"] is True and r2_om2["gain"] > 1e-5


def test_theorem2_hadamard_schur_and_kkt_optimality():
    t2 = verify_theorem2_symbolic()
    assert t2["schur_conservation_residual"] == "0"
    assert t2["merge_conservation_residual"] == "0"
    assert t2["da_tilde_dgamma_a"] == "c**2/(c**2 - 1)"
    assert t2["antipodal_kkt_multiplier"] == "c/(a - 2*b + 1)"


def test_theorem3_chunked_3sieve_closed_form():
    t3 = verify_theorem3_symbolic()
    assert abs(t3["M3_exact_exp"] - 0.1887218755) < 1e-7
    assert abs(t3["T3_step2_exact_exp"] - 0.3306722502) < 1e-7
    assert t3["T3_step1_exact_exp"] < t3["T3_step2_exact_exp"]
    assert t3["T3_step2_exact_exp"] < 0.3383 - 0.0076


def test_theorem4_inductive_4seq_pure_lsf_and_exact_lovett_fmm():
    t4 = verify_theorem4_symbolic()
    assert t4["inductive_projection_formula"] == "-1/(k - 1)"
    assert abs(t4["M4_exact_exp"] - 0.1723692859) < 1e-7
    # Exact closed form for pure-LSF 4-seq(1+1+2):
    assert abs(t4["T4_seq_pure_LSF_exact"] - 0.3704085628) < 1e-7
    assert t4["T4_seq_pure_LSF_exact"] < 0.3766 - 0.0061
    assert t4["stage2_output_mem"] < t4["M4_exact_exp"]
    # Inductive pure-LSF k=5, 6:
    assert abs(t4["k5_pure_LSF"]["T5"] - 0.415937) < 1e-4
    assert abs(t4["k6_pure_LSF"]["T6"] - 0.449695) < 1e-4
    # Exact finite-alpha Lovett FMM strictly beats pure-LSF unconditionally at proven omega = 2.371339:
    prov = t4["stage2_exact_lovett_fmm"]["proven_2371"]
    assert prov["exists_strict_improvement"] is True
    assert prov["finite_alpha_gain"] > 1e-12


def test_theorem5_antipodal_4merge_frontier_strict_gamma_plus1():
    frontier = compute_full_classical_frontier()
    by_m = {round(row["memory_exp"], 4): row for row in frontier}

    # Every single point must be strictly locked to gamma_a = +1 with strict memory/density invariants:
    for row in frontier:
        M = row["memory_exp"]
        a = row["a"]
        b = row["b"]
        c = row["c"]
        assert row["gamma_a"] == 1.0
        assert abs(4.0 + 4.0 * a + 8.0 * b - 1.0) < 1e-5
        det_G = (1.0 + a + 2.0 * b) * (1.0 + a - 2.0 * b) * ((1.0 - a) ** 2)
        assert 3.0 * M + 0.5 * math.log2(det_G) >= -1e-5
        assert row["l12"] <= M + 1e-5
        assert row["t_outer"] + M <= row["our_4merge_lsf"] + 1e-5

    # Must strictly beat published SOTA at every low-memory benchmark M in [0.1724, 0.2030]:
    assert by_m[0.1724]["our_4merge_lsf"] < 0.3766
    assert by_m[0.1750]["our_4merge_lsf"] < 0.3500  # vs CL23 0.380
    assert by_m[0.1800]["our_4merge_lsf"] < 0.3320  # vs CL23 0.352
    assert by_m[0.1887]["our_4merge_lsf"] < 0.3140  # vs CL23 0.324
    assert by_m[0.1930]["our_4merge_lsf"] < 0.3080  # vs CL23 0.315
    assert by_m[0.1980]["our_4merge_lsf"] < 0.3025  # vs CL23 0.306
    assert by_m[0.2030]["our_4merge_lsf"] < 0.2975  # vs CL23 0.298
    assert abs(by_m[0.2075]["our_4merge_lsf"] - 0.292481) < 1e-4


def test_quantum_cl23_reproduction():
    lam4 = (1.0 / 6.0) * math.log2(256.0 / 125.0)
    r_cl23 = evaluate_4quantum_general(lam4, lam4, -0.25, -1.0 / 3.0, 0.264)
    assert abs(r_cl23["time"] - 0.3276) < 0.002

    lam2 = 0.5 * math.log2(4.0 / 3.0)
    q2 = quantum_grover_bdgl_sym(lam2, 0.5)
    assert abs(q2 - 0.5 * math.log2(13.0 / 9.0)) < 1e-3


def test_experiment1_direct_measured_L12_counts():
    e1 = experiment1_filter_geometry(seed=20261129)
    for row in e1["kkt_saddle_verification"]:
        assert row["antipodal_hits"] >= 50
        assert row["simplex_hits"] >= 50
        assert row["antipodal_strictly_more_negative"] is True

    ratios = [row["measured_L12_shrink_ratio"] for row in e1["direct_L12_pair_counts"]]
    assert ratios[0] < ratios[1] < ratios[2] < ratios[3]
    assert ratios[-1] > 4.5


def test_experiment2_gegenbauer_and_3term_variance():
    e2 = experiment2_harmonic_fmm_variance(seed=20261129)
    for row in e2["gegenbauer_d1000_verification"]:
        assert row["abs_err"] < 5e-4
    for row in e2["sublinear_degree_impossibility"]:
        assert row["fails_snr_bound"] is True
    for row in e2["live_deg2_3term_variance_verification"]:
        assert row["recall"] == 1.0
        assert row["snr_rel_err"] < 0.15


def test_experiment3_strong_lll_strict_improvement():
    e3 = experiment3_end_to_end_lattice_svp(seed=20261129)
    strictly_improved = 0
    for row in e3["lattices"]:
        assert row["lll_delta"] == 0.99
        assert abs(row["init_list_min_norm"] - row["lll_shortest_norm"]) < 1e-4
        assert row["max_integer_coord_error"] < 1e-10
        assert row["total_shorter_4tuples_found"] >= 1000
        if row["strictly_improved_over_LLL_and_init"]:
            strictly_improved += 1
    assert strictly_improved >= 2
