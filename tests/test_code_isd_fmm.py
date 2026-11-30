"""Comprehensive pytest verification suite for Code-Based ISD & LWE/Subset-Sum FMM+NNS research."""

from __future__ import annotations

import math

import pytest

from research.code_isd_fmm.entropy import (
    gv_distance,
    h2,
    h2_inv,
    krawtchouk_asymptotic_log2_decay,
    log2_binom_asymp,
    normalized_krawtchouk_exact,
)
from research.code_isd_fmm.isd_baselines import (
    _rep_exp,
    bjmm_depth3,
    both_may_depth3,
    dumer,
    may_ozerov,
    mmt,
    prange,
    stern,
)
from research.code_isd_fmm.isd_fmm import audit_queries_directly
from research.code_isd_fmm.lwe_subset_sum import (
    _ternary_pair_channels,
    _ternary_rep,
    _ternary_space,
    lwe_may2021,
    rep_tree_attack,
    subset_sum_bcj,
    subset_sum_hgj,
    subset_sum_hs,
)
from research.code_isd_fmm.nns_models import (
    ALPHA_RECT_PROVEN,
    MM_225_RECT,
    MM_225_SQUARE,
    MM_IDEAL_200,
    MM_PROVEN_RECT,
    MM_PROVEN_SQUARE,
    OMEGA_9_4,
    OMEGA_PROVEN,
    effective_inner_exponent_rect,
    effective_inner_exponent_square,
    hamming_lsf_probs,
    hamming_lsf_pure,
    hamming_marginal_slope,
    hamming_nns_hybrid,
    kkk_threshold_rho,
    max_feasible_theta_for_eps,
    sparse_hamming_lsf_probs,
    sparse_hamming_lsf_pure,
    sparse_hamming_pair_prob,
    spherical_lsf_pure,
    spherical_nns_hybrid,
)
from research.code_isd_fmm.toy_empirical import (
    verify_bucket_moment_blowup_and_fix,
    verify_hamming_lsf_conservation,
    verify_kronecker_group_sketch,
)


class TestEntropyAndKrawtchouk:
    def test_binary_entropy_and_inverse(self) -> None:
        assert abs(h2(0.5) - 1.0) < 1e-14
        assert h2(0.0) == 0.0 and h2(1.0) == 0.0
        for x in [0.01, 0.11, 0.25, 0.42]:
            assert abs(h2_inv(h2(x)) - x) < 1e-12
        for R in [0.1, 0.42, 0.5, 0.8]:
            d = gv_distance(R)
            assert abs(h2(d) - (1.0 - R)) < 1e-12

    def test_krawtchouk_saddle_matches_exact(self) -> None:
        d = 1000
        for gamma in [0.1, 0.2, 0.3, 0.35]:
            for theta in [0.005, 0.01, 0.02]:
                t = int(round(theta * d))
                w = int(round(gamma * d))
                val = normalized_krawtchouk_exact(d, t, w)
                exact_dec = -math.log2(abs(val)) / d
                sad, iid = krawtchouk_asymptotic_log2_decay(gamma, theta)
                assert abs(exact_dec - sad) < 1e-3
                # Without-replacement Krawtchouk decays at least as fast as i.i.d. rho^t
                assert sad >= iid - 1e-6


class TestNNSModels:
    def test_bdgl_exact_value_and_parent_threshold(self) -> None:
        # Classic BDGL at rho = 0.5 (SVP sieving): T = 0.5 * log2(3/2) = 0.29248125
        mu_svp = -0.5 * math.log2(1.0 - 0.25)
        t_bdgl, m_bdgl, c_bdgl = spherical_lsf_pure(mu_svp, 0.5)
        assert abs(t_bdgl - 0.5 * math.log2(1.5)) < 1e-10
        assert abs(m_bdgl - mu_svp) < 1e-10
        assert abs(c_bdgl - 0.5) < 1e-10

        # Exact threshold rho* = (3 - omega) / (2*omega - 3)
        assert abs(kkk_threshold_rho(OMEGA_PROVEN) - 0.3607442) < 1e-6
        assert abs(kkk_threshold_rho(OMEGA_9_4) - 0.5) < 1e-12

        # Above threshold: ZERO gain even in ideal_large_d
        for rho in [0.50, 0.40, 0.365]:
            mu = -0.5 * math.log2(1.0 - rho * rho)
            r = spherical_nns_hybrid(mu, rho, mm=MM_PROVEN_SQUARE, sketch_model="ideal_large_d")
            assert r.improvement == 0.0 and not r.used_fmm

        # Strictly below threshold: positive gain in ideal_large_d
        for rho in [0.35, 0.25, 0.15]:
            mu = -0.5 * math.log2(1.0 - rho * rho)
            r = spherical_nns_hybrid(mu, rho, mm=MM_PROVEN_SQUARE, sketch_model="ideal_large_d")
            assert r.improvement > 0.0 and r.used_fmm
            # Verify all 6 cost components match total time_exp
            assert abs(r.time_exp - max(r.e_bucketing, r.e_feat, r.e_sketch, r.e_outer_mm, r.e_verify)) < 1e-11
            assert r.time_exp >= r.l_out_exp - 1e-11

    def test_hamming_may_ozerov_exact_identities(self) -> None:
        for gamma in [0.10, 0.20, 0.30, 0.40]:
            alpha_star = 0.5 * (1.0 - math.sqrt(1.0 - 2.0 * gamma))
            # Marginal slope at alpha_star is identically 2.0
            assert abs(hamming_marginal_slope(alpha_star, gamma) - 2.0) < 1e-9
            # Conservation identity at alpha_star: e2 - 2*e1 == -(1 - H(gamma))
            e1, e2 = hamming_lsf_probs(alpha_star, gamma)
            assert abs((e2 - 2.0 * e1) + (1.0 - h2(gamma))) < 1e-10
            # Dense regime is output-bound
            lam_dense = 1.0 - h2(alpha_star) + 0.05
            t_mo, _, _ = hamming_lsf_pure(lam_dense, gamma)
            l_out = 2.0 * lam_dense - (1.0 - h2(gamma))
            assert abs(t_mo - l_out) < 1e-10
        # Exact reduction of sparse Hamming LSF to uniform May-Ozerov LSF at w1=0.5, af=0.5
        for gamma in [0.15, 0.25, 0.35]:
            for alpha in [0.20, 0.30, 0.40]:
                e1_u, e2_u = hamming_lsf_probs(alpha, gamma)
                e1_s, e2_s = sparse_hamming_lsf_probs(0.5, gamma, 0.5, 0.5 * (1.0 - alpha))
                assert abs(e1_u - e1_s) < 1e-12
                assert abs(e2_u - e2_s) < 1e-12
        # High-precision sparse Hamming LSF baseline check
        lam_sp = sparse_hamming_pair_prob(0.20, 0.20)
        t_sp, _, _, _ = sparse_hamming_lsf_pure(lam_sp, 0.20, 0.20)
        assert abs(t_sp - 0.1265814) < 1e-5

    def test_monotonicity_across_sketch_models_and_rect_mm_advantage(self) -> None:
        # More realistic finite-d constraints must monotonically increase runtime
        mu = -0.5 * math.log2(1.0 - 0.10 * 0.10)
        r_id = spherical_nns_hybrid(mu, 0.10, mm=MM_225_RECT, sketch_model="ideal_large_d")
        r_ex = spherical_nns_hybrid(mu, 0.10, mm=MM_225_RECT, sketch_model="exact_krawtchouk")
        r_sm = spherical_nns_hybrid(mu, 0.10, mm=MM_225_RECT, sketch_model="simhash_exact")
        assert r_id.time_exp <= r_ex.time_exp + 1e-11
        assert r_ex.time_exp <= r_sm.time_exp + 1e-11
        assert r_sm.time_exp <= r_id.lsf_only_time + 1e-11

        # Rectangular MM theorem: for eps in (3 - omega, 1), square MM > 2 while rect MM < 2
        eps = 0.80
        kappa_sq = effective_inner_exponent_square(OMEGA_PROVEN, eps)
        kappa_rect = effective_inner_exponent_rect(ALPHA_RECT_PROVEN, eps)
        assert kappa_sq > 2.0
        assert kappa_rect < 2.0
        # Verify analytical max_feasible_theta_for_eps satisfies H_2(th) == (2*log2(1/rho)/eps)*th
        th = max_feasible_theta_for_eps(0.20, 0.50)
        assert th > 0.0
        assert abs(2.0 * th * math.log2(1.0 / 0.20) / h2(th) - 0.50) < 1e-10
        # And on a high-slope finite-d instance, proven rect MM beats proven square MM
        h_sq = spherical_nns_hybrid(0.03459, 0.0652, mm=MM_PROVEN_SQUARE, sketch_model="exact_krawtchouk")
        h_rc = spherical_nns_hybrid(0.03459, 0.0652, mm=MM_PROVEN_RECT, sketch_model="exact_krawtchouk")
        assert h_rc.improvement > h_sq.improvement
        assert h_rc.improvement > 5e-5


class TestISDBaselinesAndAudit:
    def test_published_isd_baselines_four_decimals(self) -> None:
        # Half-distance worst-case rates
        assert abs(prange(0.47, 0.5 * gv_distance(0.47)).time_exp - 0.0575) < 2e-4
        assert abs(stern(0.47, 0.5 * gv_distance(0.47)).time_exp - 0.0556) < 2e-4
        assert abs(dumer(0.47, 0.5 * gv_distance(0.47)).time_exp - 0.0556) < 2e-4
        assert abs(mmt(0.46, 0.5 * gv_distance(0.46)).time_exp - 0.0536) < 2e-4
        assert abs(bjmm_depth3(0.46, 0.5 * gv_distance(0.46)).time_exp - 0.0493) < 3e-4
        assert abs(may_ozerov(0.46, 0.5 * gv_distance(0.46), maxiter=250).time_exp - 0.0472) < 3e-4

        # Full-distance worst-case rates
        assert abs(prange(0.45, gv_distance(0.45)).time_exp - 0.1207) < 2e-4
        assert abs(stern(0.45, gv_distance(0.45)).time_exp - 0.1166) < 2e-4
        assert abs(dumer(0.45, gv_distance(0.45)).time_exp - 0.1162) < 2e-4
        assert abs(mmt(0.44, gv_distance(0.44)).time_exp - 0.1115) < 2e-4
        assert abs(bjmm_depth3(0.43, gv_distance(0.43)).time_exp - 0.1018) < 3e-4
        assert abs(may_ozerov(0.42, gv_distance(0.42), maxiter=250).time_exp - 0.0966) < 3e-4
        bm = both_may_depth3(0.42, gv_distance(0.42), maxiter=300)
        assert abs(bm.time_exp - 0.0953) < 3e-4

        # Exact probability conservation audit on Both-May-3 solution (2 * loss2 law)
        p = bm.params["p"]
        r2 = bm.params["r2"]
        r1 = bm.params["r1"]
        w1 = bm.params["w1"]
        eps1 = bm.params["eps1"]
        eps2 = bm.params["eps2"]
        d1 = bm.params["d1"]
        m0 = 0.42 + r2
        r0 = 1.0 - 0.42 - r2 - r1
        w = gv_distance(0.42)
        w0 = w - p - w1
        p1 = 0.5 * p + eps1
        p2 = 0.5 * p1 + eps2
        w11 = 0.5 * w1 + d1
        rep2 = _rep_exp(m0, p1, p2)
        rep1 = _rep_exp(m0, p, p1) + _rep_exp(r1, w1, w11)
        loss2 = max(0.0, r2 - rep2)
        L1 = log2_binom_asymp(m0, p1) - r2 - r1 * (1.0 - h2(w11 / r1)) - loss2
        pr_m0 = log2_binom_asymp(m0, p) + _rep_exp(m0, p, p1) - 2.0 * log2_binom_asymp(m0, p1)
        pr_r1 = log2_binom_asymp(r1, w1) + _rep_exp(r1, w1, w11) - 2.0 * log2_binom_asymp(r1, w11)
        pr_r0 = log2_binom_asymp(r0, w0) - r0
        log_prob = log2_binom_asymp(m0, p) + log2_binom_asymp(r1, w1) + log2_binom_asymp(r0, w0) - log2_binom_asymp(1.0, w)
        # At GV distance H(w) = 1 - R = r0 + r1 + r2:
        # 2*L1 has -2*r2: one -r2 combines with -(r0+r1) into -(1-R) = -H(w) inside log_prob,
        # and the second -r2 combines with -r1 into -(r1+r2) inside E[surviving reps]!
        lhs = 2.0 * L1 + pr_m0 + pr_r1 + pr_r0
        rhs = log_prob + rep1 - (r1 + r2) - 2.0 * loss2
        assert abs(lhs - rhs) < 1e-8

    def test_isd_worst_case_barrier_and_lpn_window(self) -> None:
        # Worst-case FD: zero gain even at omega=2.25 and ideal_large_d
        bm_fd = both_may_depth3(0.42, gv_distance(0.42), maxiter=250)
        for mm in (MM_PROVEN_RECT, MM_225_SQUARE):
            aud = audit_queries_directly(bm_fd.nns_queries, mm, "ideal_large_d")
            assert all(q["delta_total_n"] == 0.0 for q in aud)

        # High-error LPN window: strictly positive gain even under exact finite-d Krawtchouk at proven omega!
        bm_lpn = both_may_depth3(0.20, 0.35, maxiter=250)
        aud_lpn = audit_queries_directly(bm_lpn.nns_queries, MM_PROVEN_RECT, "exact_krawtchouk")
        assert any(q["delta_total_n"] > 1e-5 for q in aud_lpn)


class TestLWESubsetSum:
    def test_subset_sum_baselines_and_correlation_identities(self) -> None:
        assert abs(subset_sum_hs().time_exp - 0.5) < 1e-12
        assert abs(subset_sum_hgj().time_exp - 0.3371) < 3e-4
        assert abs(subset_sum_bcj(4).time_exp - 0.2909) < 3e-4

        # Exact HGJ correlations: 1/3 at level 0 (p_in=0.25 -> 0.5), 1/7 at level 1 (0.125 -> 0.25)
        ch0 = _ternary_pair_channels(0.25, 0.0, 0.50, 0.0)
        ch1 = _ternary_pair_channels(0.125, 0.0, 0.25, 0.0)
        assert abs(ch0["rho_signed"] - 1.0 / 3.0) < 1e-12
        assert abs(ch1["rho_signed"] - 1.0 / 7.0) < 1e-12

        # Exact double-counting identity: pair_prob_exp >= 0
        for alpha in [0.0, 0.02, 0.05]:
            s_in = _ternary_space(0.25 + alpha, alpha)
            s_out = _ternary_space(0.5, 0.0)
            r_out = _ternary_rep(0.5, 0.0, alpha)
            assert 2.0 * s_in >= s_out + r_out - 1e-12

    def test_may2021_ternary_and_filtered_lsf(self) -> None:
        m_dense = lwe_may2021("ternary", 2.0 / 3.0, depth=4)
        assert abs(m_dense.time_over_S - 0.2566) < 1e-3
        m_ntru = lwe_may2021("ternary", 0.50, depth=4)
        assert abs(m_ntru.time_over_S - 0.2366) < 1e-3

        # Filtered LSF strictly improves on both BCJ-4 and May 2021 dense ternary
        ss_lsf = rep_tree_attack(0.5, 0.0, 1.0, depth=4, use_lsf=True, use_fmm=False, maxiter=250)
        assert ss_lsf.time_exp < 0.288
        s_tern = _ternary_space(1.0 / 3.0, 1.0 / 3.0)
        lwe_lsf = rep_tree_attack(1.0 / 3.0, 1.0 / 3.0, s_tern, depth=4, use_lsf=True, use_fmm=False, maxiter=250)
        assert lwe_lsf.time_over_S < m_dense.time_over_S - 0.004


class TestToyEmpirical:
    def test_kronecker_group_sketch_orthogonality_and_recovery(self) -> None:
        k_low = verify_kronecker_group_sketch(d=128, m_list=256, group_size=8, t_half=2, d1=32, gamma=0.25, n_trials=12, seed=7)
        assert 0.85 <= k_low.empirical_bg_var_ratio <= 1.15
        # Standard error of the planted entry mean is G * sqrt(D / n_trials)
        se_low = k_low.group_size * math.sqrt(k_low.d_total / 12.0)
        assert abs(k_low.empirical_signal_mean - k_low.theoretical_signal) < 2.5 * se_low

        k_hi = verify_kronecker_group_sketch(d=128, m_list=256, group_size=4, t_half=1, d1=64, gamma=0.10, n_trials=12, seed=8)
        assert 0.85 <= k_hi.empirical_bg_var_ratio <= 1.15
        assert abs(k_hi.empirical_signal_mean - k_hi.theoretical_signal) / k_hi.theoretical_signal < 0.10
        assert k_hi.planted_recovery_rate >= 0.90

    def test_bucket_moment_blowup_and_orthogonal_rotation_fix(self) -> None:
        b = verify_bucket_moment_blowup_and_fix(d=256, alpha_bucket=0.25, gamma_pair=0.25, t_deg=4, n_samples=1500, seed=9)
        # Unrotated p-biased exhibits > 2x signal variance blowup
        assert b.pbiased_emp_sig_var_per_coord > 2.0
        # Rotated SimHash and clipped sub-Gaussian both restore ~1.0 variance
        assert 0.85 <= b.rotated_simhash_sig_var_per_coord <= 1.15
        assert 0.85 <= b.rotated_clipped_sig_var_per_coord <= 1.15
        assert b.rotated_clipped_rho_emp > 0.85 * b.rho_res

    def test_hamming_lsf_finite_d_conservation(self) -> None:
        c = verify_hamming_lsf_conservation(d=24, w_alpha=6, w_gamma=6, n_filters=150000, seed=10)
        assert c["p1_rel_err"] < 0.05
        assert c["p2_rel_err"] < 0.15


def test_saved_results_pass_independent_conservation_audit() -> None:
    from pathlib import Path
    from research.code_isd_fmm.audit_conservation import audit_results

    results_path = Path("results/code_isd_fmm_results.json")
    if results_path.exists():
        checks = audit_results(results_path)
        assert len(checks) >= 6
        assert all(line.startswith("PASS:") for line in checks)
