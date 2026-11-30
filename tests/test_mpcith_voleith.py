"""Comprehensive CPU-only pytest suite for NIST Round 3 MPCitH / VOLEitH cryptanalysis & live F_256 fault verification."""

from __future__ import annotations

import math
import random

import pytest

from research.mpcith_voleith.cryptanalysis import (
    GROVER_OPT_CONST,
    GROVER_OPT_THETA,
    NIST_BASELINES,
    analyze_cipherpow_vs_keccak_tradeoffs,
    analyze_faest_v3_forgery,
    analyze_mqom_forgery,
    analyze_multiuser_correlated_ggm,
    analyze_sdith_v3_forgery,
    grover_work_log2,
    log2_binom,
    log2_binomial_tail,
    log2_sum_exp2,
    multicollision_log2_prob,
    multicollision_threshold_log2_Q,
    rivain_cipherpow_factor,
    simulate_bavc_topen_acceptance,
    simulate_faest_topen_acceptance,
)
from research.mpcith_voleith.gf256 import (
    GF256,
    gf256_add,
    gf256_dot,
    gf256_inv,
    gf256_matvec,
    gf256_mul,
    gf256_poly_eval,
    gf256_pow,
    gf256_rank,
    gf256_solve_linear,
)
from research.mpcith_voleith.params import (
    FAEST_V3_PARAMS,
    MQOM_V21_PARAMS,
    MQOM_V3_PARAMS,
    SDITH_V3_PARAMS,
    SDITH_V3_TCITH_PARAMS,
)
from research.mpcith_voleith.toy_piop_fault import (
    ToyMQOMPIOP,
    ToyVOLEitHPIOP,
    attack_mqom_extract_linear_eq,
    attack_voleith_single_fault_byte_recovery,
    benchmark_countermeasure_overheads,
    run_mqom_full_key_recovery,
    run_sifa_attack_experiment,
)


# =============================================================================
# 1. Exact Round 3 Parameter Tables & Signature Byte Formulas (60 Instances)
# =============================================================================
class TestRound3Parameters:
    def test_faest_v3_all_12_instances_exact_sig_sizes_and_invariants(self):
        assert len(FAEST_V3_PARAMS) == 12
        for name, p in FAEST_V3_PARAMS.items():
            assert p.computed_sig_bytes() == p.sig_bytes, f"Sig size mismatch on {name}"
            assert p.tau1 * p.k + p.tau0 * (p.k - 1) == p.lam - p.w_grind
            assert p.d_zk == 7
            assert p.n_mask == 10
            assert p.total_leaves_L > 0

    def test_sdith_v3_all_12_instances_exact_sig_sizes_and_soundness(self):
        assert len(SDITH_V3_PARAMS) == 12
        for name, p in SDITH_V3_PARAMS.items():
            assert p.computed_sig_bytes() == p.sig_bytes, f"Sig size mismatch on {name}"
            assert p.d == 4
            assert p.k_rsd + p.codim == p.n
            # Official SDitH v3.0 soundness equation: tau * kappa - log2(d) + w_pow >= lam
            assert p.tau * p.kappa - int(math.log2(p.d)) + p.w_pow >= p.lam

    def test_mqom_v3_all_18_instances_exact_sig_sizes_and_soundness(self):
        assert len(MQOM_V3_PARAMS) == 18
        for name, p in MQOM_V3_PARAMS.items():
            assert p.computed_sig_bytes() == p.sig_bytes, f"Sig size mismatch on {name}"
            # Batching soundness: |K|^eta = 2^lam
            assert p.eta * p.K_bits == p.lam
            # Opening + grinding soundness: (2/N)^tau * 2^{-w} <= 2^{-lam}
            assert p.tau * (p.log2_N - 1) + p.w_grind >= p.lam

    def test_mqom_v21_all_18_instances_exact_sig_sizes(self):
        assert len(MQOM_V21_PARAMS) == 18
        for name, p in MQOM_V21_PARAMS.items():
            assert p.computed_sig_bytes() == p.sig_bytes, f"Sig size mismatch on {name}"
            assert p.eta * p.K_bits == p.lam
            assert p.tau * (p.log2_N - 1) + p.w_grind >= p.lam


# =============================================================================
# 2. Symbolic & Numerical Cryptanalysis Verification
# =============================================================================
class TestCryptanalysisMath:
    def test_grover_opt_theta_satisfies_tan_eq_2theta(self):
        lhs = math.tan(GROVER_OPT_THETA)
        rhs = 2.0 * GROVER_OPT_THETA
        assert abs(lhs - rhs) < 1e-12
        assert abs(GROVER_OPT_CONST - 0.6900250698446505) < 1e-12

    def test_grover_work_limits_and_no_underflow_at_256_bits(self):
        # Unconstrained Grover: ~0.5 * beta + log2(0.6897)
        w_unc_128 = grover_work_log2(128.0, None)
        assert abs(w_unc_128 - (64.0 + math.log2(GROVER_OPT_CONST))) < 1e-9

        # Depth-limited MAXDEPTH = 2^64 at beta = 256 (deeply depth-capped: 256 - 64 - 2 = 190)
        w_md64_256 = grover_work_log2(256.0, 64.0)
        assert abs(w_md64_256 - 190.0) < 1e-9

        # Depth-limited MAXDEPTH = 2^64 at beta = 192 (192 - 64 - 2 = 126)
        w_md64_192 = grover_work_log2(192.0, 64.0)
        assert abs(w_md64_192 - 126.0) < 1e-9

        # Continuity & monotonicity across transition around beta = 128, D_Q = 64
        prev = -1.0
        for beta in [10.0, 60.0, 120.0, 127.0, 128.0, 129.0, 130.0, 140.0, 192.0, 256.0]:
            cur = grover_work_log2(beta, 64.0)
            assert cur > prev
            prev = cur

        # Monotonicity in depth budget: smaller depth cap -> higher or equal total work
        assert grover_work_log2(192.0, 40.0) > grover_work_log2(192.0, 64.0) > grover_work_log2(192.0, 96.0)

    def test_binomial_tail_matches_exact_small_n(self):
        p = 0.25
        exact_tail = sum(math.comb(10, j) * (p**j) * ((1.0 - p) ** (10 - j)) for j in range(4, 11))
        computed = 2.0 ** log2_binomial_tail(10, 4, math.log2(p))
        assert abs(computed - exact_tail) / exact_tail < 1e-12

        # Extreme probability p = 2^-128 must not underflow
        tail_128 = log2_binomial_tail(17, 1, -128.0)
        assert abs(tail_128 - (math.log2(17) - 128.0)) < 1e-9

    def test_rivain_cipherpow_2026_1625_factor(self):
        assert abs(rivain_cipherpow_factor(2) - 4.0 / 3.0) < 1e-12
        assert rivain_cipherpow_factor(2) > rivain_cipherpow_factor(3) > rivain_cipherpow_factor(4) > 1.0

    def test_faest_v3_degree7_soundness_loss_and_sdith_comparison(self):
        r_f128 = analyze_faest_v3_forgery(FAEST_V3_PARAMS["FAEST-128s"])
        # Exact log2(7) soundness loss relative to 128
        assert abs(r_f128.classical_queries_log2 - (128.0 - math.log2(7))) < 1e-9
        assert abs(r_f128.soundness_loss_bits - math.log2(7)) < 1e-9

        # SDitH v3.0 Keccak explicitly pads tau*kappa + w_pow = lam + log2(4), so zero query loss
        r_s128_k = analyze_sdith_v3_forgery(SDITH_V3_PARAMS["SDitH3-L1-gf2-short"])
        assert abs(r_s128_k.classical_queries_log2 - 128.0) < 1e-9
        assert r_s128_k.classical_gates_log2 > NIST_BASELINES[128]["cl_gates_log2"]

        # SDitH v3.0 -cipherpow matches Rivain 4/3 IC loss (-0.415 bits) and Jaques+2020 G-cost (93.00)
        r_s128_c = analyze_sdith_v3_forgery(SDITH_V3_PARAMS["SDitH3-L1-gf2-short-cipherpow"])
        assert abs(r_s128_c.classical_queries_log2 - (128.0 - math.log2(4.0 / 3.0))) < 1e-9
        assert abs(r_s128_c.qrom_md64_gcost_log2 - 93.0) < 1e-6

    def test_cipherpow_vs_keccak_tradeoff_signs(self):
        rows = analyze_cipherpow_vs_keccak_tradeoffs(maxdepth_log2=64.0)
        assert len(rows) == 13
        for row in rows:
            # Switching Keccak -> cipherpow always reduces raw gate-level security (cashes in Keccak cushion)
            assert row["classical_gate_security_delta_bits"] < 0.0
            assert row["qrom_md64_gcost_delta_bits"] < 0.0

    def test_mqom_table22_and_multiuser_correlated_ggm(self):
        mu_res = analyze_multiuser_correlated_ggm(log2_U=30.0)
        for item in mu_res["table22_verification"]:
            # CT vs OT gap must match Table 22 within 0.1 bits across all rows
            assert abs(item["ct_ot_gap_spec"] - item["ct_ot_gap_formula"]) <= 0.1
            # Conservative e-factor bound matches Table 22 within <= 0.35 bits
            assert abs(item["ct_spec"] - item["ct_conservative_e"]) <= 0.35
            assert abs(item["ot_spec"] - item["ot_conservative_e"]) <= 0.35

        # Verify FAEST L3/L5 128-bit IV has pairwise collisions at Q_tot = 2^64 (prob=1.0)
        by_scheme = {r["scheme"]: r for r in mu_res["multiuser_degradation"]}
        faest256_q64 = by_scheme["FAEST-256s (128-bit IV)"]["scenarios"][-1]
        assert faest256_q64["mu_likely_p_ge_half"] >= 2
        assert faest256_q64["concrete_sym_loss_bits"] >= 1.0

        # Verify MQOM v2.1 salt-less root seed bug ([Del26]) loses 30 bits at Q=2^30 and 64 bits at Q=2^64
        mqom21 = by_scheme["MQOM2.1-L1-gf16-short-5r"]
        assert mqom21["scenarios"][0]["concrete_sym_loss_bits"] == 30.0
        assert mqom21["scenarios"][-1]["concrete_sym_loss_bits"] == 64.0

    def test_bavc_topen_simulation_reasonable_range(self):
        res = simulate_bavc_topen_acceptance(tau=11, n_leaves_per_tree=2048, t_open=109, trials=2000, seed=1)
        assert 0.15 <= res["acceptance_prob"] <= 0.35
        assert res["soundness_bonus_bits"] > 1.5

        # FAEST-128s aggressive T_open gives >4 bits bonus, whereas FAEST-256f loose T_open gives <0.5 bits
        f128s = simulate_faest_topen_acceptance(FAEST_V3_PARAMS["FAEST-128s"], trials=2000, seed=2)
        f256f = simulate_faest_topen_acceptance(FAEST_V3_PARAMS["FAEST-256f"], trials=2000, seed=3)
        assert f128s["soundness_bonus_bits"] > 4.0
        assert f256f["soundness_bonus_bits"] < 0.5

    def test_sdith_tcith_and_mqom21_k1_kz_discount_vs_mqom3_elimination(self):
        # Shared-hash 5-round TCitH (SDitH3-TCitH & MQOM v2.1) suffers a ~log2(tau)-bit KZ discount at k*=1
        for p in SDITH_V3_TCITH_PARAMS.values():
            r = analyze_sdith_v3_forgery(p, maxdepth_log2=64.0)
            assert r.classical_kz_opt_k == 1
            assert 3.5 <= r.soundness_loss_bits <= math.log2(p.tau) + 0.05

        for p in list(MQOM_V21_PARAMS.values())[:6]:
            r = analyze_mqom_forgery(p, maxdepth_log2=64.0)
            assert r.classical_kz_opt_k == 1
            assert 3.5 <= r.soundness_loss_bits <= math.log2(p.tau) + 0.05

        # Independent per-execution batching in MQOM v3.0 eliminates the k*=1 KZ discount (k*=0!)
        for p in MQOM_V3_PARAMS.values():
            r = analyze_mqom_forgery(p, maxdepth_log2=64.0)
            assert r.classical_kz_opt_k == 0
            assert r.soundness_loss_bits <= 0.42  # only Rivain 4/3 IC factor (0.415 bits)


# =============================================================================
# 3. Exact F_256 Finite Field Axioms & Linear Solver
# =============================================================================
class TestGF256:
    def test_mul_matches_schoolbook_and_inverses_exhaustive(self):
        for a in range(1, 256):
            inv_a = gf256_inv(a)
            assert gf256_mul(a, inv_a) == 1
            assert gf256_pow(a, 255) == 1
            assert gf256_add(a, a) == 0
        rng = random.Random(42)
        for _ in range(500):
            a, b, c = rng.randrange(256), rng.randrange(256), rng.randrange(256)
            assert gf256_mul(a, b) == GF256.mul_direct(a, b)
            assert gf256_mul(a, b) == gf256_mul(b, a)
            assert gf256_mul(a, gf256_add(b, c)) == gf256_add(gf256_mul(a, b), gf256_mul(a, c))

    def test_gaussian_elimination_exact_and_singular_detection(self):
        rng = random.Random(123)
        n = 10
        while True:
            A = [[rng.randrange(256) for _ in range(n)] for _ in range(n)]
            if gf256_rank(A) == n:
                break
        x_true = [rng.randrange(256) for _ in range(n)]
        b = gf256_matvec(A, x_true)
        x_sol = gf256_solve_linear(A, b)
        assert x_sol == x_true

        # Singular system returns None
        A_sing = [row[:] for row in A]
        A_sing[-1] = A_sing[0][:]
        assert gf256_solve_linear(A_sing, b) is None

        # Inconsistent overdetermined system returns None
        A_over = A + [A[0][:]]
        b_over = b + [b[0] ^ 1]
        assert gf256_solve_linear(A_over, b_over) is None


# =============================================================================
# 4. Live Synthetic F_256 PIOP Single-Bit Fault Key Recovery & Countermeasures
# =============================================================================
class TestLivePIOPFaultAttacks:
    def test_voleith_honest_sign_verify_and_tamper_rejection(self):
        scheme = ToyVOLEitHPIOP(depth=5)
        kp = scheme.keygen(num_pairs=6, seed=42)
        rng = random.Random(99)
        msg = b"test-message-voleith"
        sig = scheme.sign(kp, msg, rng, tier="tier0")
        assert sig is not None
        assert scheme.verify(kp.pk_bytes, msg, sig) is True
        assert scheme.verify(kp.pk_bytes, b"wrong-msg", sig) is False

    def test_voleith_2026_3064_single_bit_fault_100pct_full_key_recovery(self):
        scheme = ToyVOLEitHPIOP(depth=5)
        for seed in range(300, 305):
            kp = scheme.keygen(num_pairs=6, seed=seed)
            rng = random.Random(seed + 1000)
            recovered = [0] * (2 * kp.num_pairs)
            for j in range(kp.num_pairs):
                for side in (0, 1):
                    mask = 1 << ((j + side) % 8)
                    msg = f"fault-{seed}-{j}-{side}".encode()
                    fsig = scheme.sign(kp, msg, rng, fault_pair=j, fault_side=side, fault_mask=mask, tier="tier0")
                    assert fsig is not None
                    val, queries = attack_voleith_single_fault_byte_recovery(
                        scheme, kp.pk_bytes, msg, fsig, j, side, mask
                    )
                    assert val == kp.witness[2 * j + (1 - side)]
                    assert 1 <= queries <= 256
                    recovered[2 * j + (1 - side)] = val
            assert tuple(recovered) == kp.witness

    def test_mqom_2026_3064_single_bit_fault_100pct_full_key_recovery(self):
        for n, seed in [(6, 501), (8, 502), (8, 503)]:
            res = run_mqom_full_key_recovery(n=n, seed=seed)
            assert res["key_recovered_exact"] is True
            assert res["linear_eqs_collected"] == n
            assert res["avg_hash_queries_per_fault"] <= 256.0

    def test_tier15_and_tier2_block_2026_3064_differential_faults(self):
        # VOLEitH Tier 1.5 and Tier 2 must suppress faulty signatures when effective
        scheme = ToyVOLEitHPIOP(depth=5)
        kp = scheme.keygen(num_pairs=4, seed=888)
        for tier in ("tier1.5", "tier2", "tier3"):
            rng = random.Random(889)
            blocked = 0
            for t in range(10):
                sig = scheme.sign(kp, f"m-{t}".encode(), rng, fault_pair=0, fault_side=0, fault_mask=1, tier=tier)
                if sig is None:
                    blocked += 1
            # Every effective fault (all 10 except 1/256 accidental r_b==0) is blocked!
            assert blocked >= 9

        # MQOM Tier 1.5 and Tier 2 must suppress faulty signatures
        m_scheme = ToyMQOMPIOP(n=6, tau=4, eta=2, depth=4)
        mkp = m_scheme.keygen(n=6, seed=777)
        for tier in ("tier1.5", "tier2"):
            rng = random.Random(778)
            blocked = 0
            for t in range(10):
                sig = m_scheme.sign(mkp, f"mm-{t}".encode(), rng, fault_exec=0, fault_eq=0, fault_var=0, fault_bit=0, tier=tier)
                if sig is None:
                    blocked += 1
            assert blocked >= 9

    def test_sifa_2026_3019_bypasses_tier2_and_is_blocked_by_tier3_masking(self):
        res_t2 = run_sifa_attack_experiment(num_pairs=3, fault_prob=0.50, samples_per_bit=24, tier="tier2", seed=9001)
        assert res_t2["full_key_recovered"] is True
        assert res_t2["bit_accuracy"] == 1.0
        assert res_t2["mean_survival_true_bit0"] == 1.0
        assert res_t2["mean_survival_true_bit1"] < 0.70

        res_t3 = run_sifa_attack_experiment(num_pairs=3, fault_prob=0.50, samples_per_bit=24, tier="tier3", seed=9001)
        assert res_t3["full_key_recovered"] is False
        assert 0.25 <= res_t3["bit_accuracy"] <= 0.75
        # Survival rates for true bit=0 and true bit=1 are both ~1 - 0.5*p_f = 0.75!
        assert abs(res_t3["mean_survival_true_bit0"] - res_t3["mean_survival_true_bit1"]) < 0.15

    def test_countermeasure_overhead_benchmark_structure(self):
        bench = benchmark_countermeasure_overheads(iters=15, seed=123)
        live = bench["toy_f256_live_timings"]
        assert set(live.keys()) == {"tier0", "tier1", "tier1.5", "tier2", "tier3"}
        # Tier 2 (full Verify-After-Sign) must be significantly heavier than Tier 1.5 (direct eval)
        assert live["tier2"]["relative_to_tier0"] > live["tier1.5"]["relative_to_tier0"]
        assert len(bench["round3_extrapolated_overheads"]) == 11
