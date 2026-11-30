"""Comprehensive pytest suite for ZK-SNARK Arithmetization-Oriented Algebraic Cryptanalysis
and Lattice-Folding NTT Soundness (all CPU-only, deterministic, 100% exact verification)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pytest

from research.zk_algebraic_cryptanalysis.finite_field_gb import (
    MPoly,
    analyze_macaulay_system,
    froberg_hilbert_series,
    froberg_semi_regular_dreg,
    gf_nullspace,
    gf_rank_and_rref,
    modinv,
    solve_freelunch_fglm,
    solve_macaulay_elimination,
    upoly_eval,
    upoly_roots_mod_p,
    verify_freelunch_groebner_basis,
)
from research.zk_algebraic_cryptanalysis.ao_ciphers import (
    PRIME_BABYBEAR,
    PRIME_GOLDILOCKS,
    PRIME_KOALABEAR,
    AnemoiCipher,
    Poseidon2Cipher,
    ReinforcedConcreteBricksCipher,
    RescuePrimeCipher,
    Tip5ReducedCipher,
)
from research.zk_algebraic_cryptanalysis.empirical_dreg_experiments import (
    run_experiment_1_real_prime_subspace_trails,
    run_experiment_2_empirical_dreg_scanner,
    run_experiment_3_live_cico_solvers,
)
from research.zk_algebraic_cryptanalysis.deployed_security_margins import (
    DEPLOYED_ZK_HASHES,
    evaluate_all_deployed_hashes,
)
from research.zk_algebraic_cryptanalysis.lattice_ntt_soundness import (
    evaluate_deployed_lattice_folding_protocols,
    extract_shortest_zero_divisor_lll,
    find_prime_with_exact_splitting,
    run_live_challenge_collision_verification,
)
from research.zk_algebraic_cryptanalysis.adversarial_audit import (
    run_adversarial_self_audit,
    verify_symbolic_proofs,
)


# =============================================================================
# 1. Exact Finite-Field GB / Macaulay / FGLM Engine Tests
# =============================================================================

class TestFiniteFieldGBEngine:
    def test_modinv_prime_and_composite(self):
        # Prime modulus
        assert (7 * modinv(7, 257)) % 257 == 1
        assert (123456 * modinv(123456, PRIME_BABYBEAR)) % PRIME_BABYBEAR == 1
        # Composite modulus p - 1 (critical for x^{1/alpha} S-box exponents!)
        assert (3 * modinv(3, 256)) % 256 == 1
        assert (7 * modinv(7, PRIME_BABYBEAR - 1)) % (PRIME_BABYBEAR - 1) == 1
        assert (3 * modinv(3, PRIME_KOALABEAR - 1)) % (PRIME_KOALABEAR - 1) == 1

    def test_gf_rref_and_nullspace_small_and_babybear(self):
        for p in (257, PRIME_BABYBEAR, PRIME_KOALABEAR):
            A = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]], dtype=np.int64)
            rank, rref, pivots = gf_rank_and_rref(A, p, return_rref=True)
            assert rank == 2
            assert rref is not None
            assert len(pivots) == 2
            ns = gf_nullspace(A, p)
            assert ns.shape == (1, 3)
            # Exact zero product A @ ns.T == 0 mod p
            for i in range(3):
                val = sum(int(A[i, j]) * int(ns[0, j]) for j in range(3)) % p
                assert val == 0

    def test_froberg_hilbert_series_and_dreg_exact(self):
        # Square complete intersection: 3 eqs of deg 3 in 3 vars -> Macaulay bound 1 + 3*2 = 7
        assert froberg_semi_regular_dreg(3, [3, 3, 3]) == 7
        hs = froberg_hilbert_series(3, [3, 3, 3], 8)
        # (1 + z + z^2)^3 = 1 + 3z + 6z^2 + 7z^3 + 6z^4 + 3z^5 + z^6 + 0z^7 + ...
        assert hs[:8] == [1, 3, 6, 7, 6, 3, 1, 0]
        # Overdetermined by 1: 4 eqs of deg 3 in 3 vars -> first non-pos at D=5
        # (1+3z+6z^2+7z^3+6z^4+3z^5+z^6)*(1-z^3) = 1+3z+6z^2+6z^3+3z^4-3z^5...
        assert froberg_semi_regular_dreg(3, [3, 3, 3, 3]) == 5

    def test_cantor_zassenhaus_exact_roots(self):
        p = 65537
        # (x - 5)(x - 100)(x - 42000) mod 65537
        roots_true = [5, 100, 42000]
        poly = [1]
        for r in roots_true:
            # multiply by (x - r)
            nxt = [0] * (len(poly) + 1)
            for i, c in enumerate(poly):
                nxt[i] = (nxt[i] - c * r) % p
                nxt[i + 1] = (nxt[i + 1] + c) % p
            poly = nxt
        roots_found = upoly_roots_mod_p(poly, p)
        assert roots_found == roots_true
        for r in roots_found:
            assert upoly_eval(poly, r, p) == 0

    def test_freelunch_fglm_recovers_exact_planted_solution(self):
        p = 257
        x, y = MPoly.var(2, p, 0), MPoly.var(2, p, 1)
        f1 = x ** 3 - y - ((11 ** 3 - 29) % p)
        f2 = y ** 3 + x.scale(3) - ((29 ** 3 + 3 * 11) % p)
        fl = verify_freelunch_groebner_basis([f1, f2], [1, 1])
        assert fl["is_zero_dim_pure_power_gb"]
        assert fl["quotient_ring_dim"] == 9
        res = solve_freelunch_fglm([f1, f2], [1, 1], target_var=0)
        assert (11, 29) in res["verified_solutions"]


# =============================================================================
# 2. AO Ciphers, Real-Prime Subspace Trails & Degenerate Matrix Guard Tests
# =============================================================================

class TestAOCiphersAndSubspaceTrails:
    def test_real_babybear_t16_rp13_3d_affine_collapse(self):
        bb = Poseidon2Cipher(PRIME_BABYBEAR, t=16, alpha=7, r_f_init=4, r_p=13, r_f_final=4)
        ks = bb.partial_round_krylov_subspace(13)
        assert ks["krylov_matrix_rank"] == 13
        assert ks["subspace_dim"] == 3
        base = [i * 5 + 1 for i in range(16)]
        _, ref_sb = bb.eval_partial_rounds_only(base)
        for coeffs in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (123, 456, 789)]:
            pt = [
                (base[j] + sum(coeffs[b] * ks["subspace_basis"][b][j] for b in range(3))) % PRIME_BABYBEAR
                for j in range(16)
            ]
            _, sb = bb.eval_partial_rounds_only(pt)
            assert sb == ref_sb

    def test_real_babybear_t24_rp21_and_koalabear_t24_rp23_collapse(self):
        bb24 = Poseidon2Cipher(PRIME_BABYBEAR, t=24, alpha=7, r_f_init=4, r_p=21, r_f_final=4)
        ks_bb24 = bb24.partial_round_krylov_subspace(21)
        assert ks_bb24["subspace_dim"] == 3

        kb24 = Poseidon2Cipher(PRIME_KOALABEAR, t=24, alpha=3, r_f_init=4, r_p=23, r_f_final=4)
        ks_kb24 = kb24.partial_round_krylov_subspace(23)
        assert ks_kb24["subspace_dim"] == 1

    def test_audit7_degenerate_repeated_diagonal_infinite_subspace(self):
        """Adversarial verification of Audit 7: if M_I = J_t + diag(mu) has a repeated diagonal
        entry mu_1 == mu_2, then v = e_1 - e_2 is an EIGENVECTOR of M_I with e_0^T M_I^k v == 0
        for INFINITELY MANY partial rounds k (even k = 100 >> t = 8)!"""
        p = 257
        t = 8
        # Deliberately set repeated diagonal entry mu_1 = mu_2 = 5!
        bad_diag = [1, 5, 5, 3, 4, 6, 7, 8]
        bad_p2 = Poseidon2Cipher(p, t=t, alpha=3, r_f_init=0, r_p=30, r_f_final=0, diag_offsets=bad_diag)
        ks = bad_p2.partial_round_krylov_subspace(30)
        assert ks["subspace_dim"] >= 1, "Repeated diagonal MUST create an infinite-round invariant subspace!"
        # Verify ALL 30 partial rounds (30 >> t=8!) keep constant S-box inputs along v!
        base = [1, 2, 3, 4, 5, 6, 7, 8]
        _, ref_sb = bad_p2.eval_partial_rounds_only(base)
        v = ks["subspace_basis"][0]
        for u in (1, 17, 99, 250):
            pt = [(base[j] + u * v[j]) % p for j in range(t)]
            _, sb = bad_p2.eval_partial_rounds_only(pt)
            assert sb == ref_sb

    def test_all_experiment_1_real_prime_subspace_trails(self):
        rows = run_experiment_1_real_prime_subspace_trails()
        assert len(rows) == 7
        assert all(r["observed_exact_degree_after_k"] == 1 and r["verified_constant_sbox_inputs"] for r in rows)
        collapsed = [r["config"] for r in rows if r["full_middle_layer_collapsed"]]
        assert len(collapsed) == 3  # Legacy BB t=16, RISC0 BB t=24, KoalaBear t=24!


# =============================================================================
# 3. Empirical D_reg Rank Drops & Live End-to-End CICO Solvers
# =============================================================================

class TestEmpiricalDregAndLiveSolvers:
    def test_experiment_2_empirical_dreg_and_rank_drops(self):
        rows = run_experiment_2_empirical_dreg_scanner()
        by_name = {r["primitive"]: r for r in rows}
        # Poseidon2: strictly semi-regular in Macaulay, AND partial-only is FreeLunch GB!
        assert by_name["Poseidon2 (Partial-only, t=3, a=3, R_P=3)"]["is_semiregular_upto_max_deg"] is True
        assert by_name["Poseidon2 (Partial-only, t=3, a=3, R_P=3)"]["is_freelunch_gb"] is True
        assert by_name["Poseidon2 (Full+Partial, t=3, a=3, RF=2, RP=2)"]["is_semiregular_upto_max_deg"] is True
        # Rescue-Prime: non-semi-regular rank drop at D=4 (prime-independent across F_257 and F_101!)
        assert by_name["Rescue-Prime (t=2, a=3, R=2)"]["first_non_semireg_degree"] == 4
        assert by_name["Rescue-Prime (t=2, a=3, R=2)"]["max_hom_rank_defect"] >= 10
        assert by_name["Rescue-Prime (cross-prime F_101, t=2, a=3, R=2)"]["first_non_semireg_degree"] == 4
        # Anemoi: non-semi-regular rank drop at D=4
        assert by_name["Anemoi Flystel (l=1, t=2, a=3, R=2)"]["first_non_semireg_degree"] == 4
        assert by_name["Anemoi Flystel (l=1, t=2, a=3, R=2)"]["max_hom_rank_defect"] >= 10
        # Reinforced Concrete Bricks (no Bars): massive rank drop right at D=3!
        assert by_name["Reinforced Concrete Bricks (t=3, d=3, R=2, no Bars)"]["first_non_semireg_degree"] == 3
        assert by_name["Reinforced Concrete Bricks (t=3, d=3, R=2, no Bars)"]["max_hom_rank_defect"] >= 40

    def test_experiment_3_all_live_cico_solvers_verified(self):
        solved = run_experiment_3_live_cico_solvers()
        assert len(solved) == 10
        for r in solved:
            assert r["verified_against_cipher"] is True
            assert len(r["recovered_xs"]) >= 1
        # Check real KoalaBear & real BabyBear FreeLunch solves succeeded!
        cases = {r["case"]: r for r in solved}
        assert cases["Poseidon2 Partial FreeLunch (REAL KoalaBear, t=4, a=3, R_P=4)"]["quotient_dim"] == 81
        assert cases["Poseidon2 Partial FreeLunch (REAL BabyBear, t=4, a=7, R_P=3)"]["quotient_dim"] == 343
        assert cases["Anemoi Flystel CICO-1 (p=257, l=1, a=3, R=1)"]["min_poly_degree"] == 5
        assert cases["Reinforced Concrete Bricks-only CICO-1 (p=257, t=3, d=3, R=2)"]["min_poly_degree"] == 9


# =============================================================================
# 4. Deployed Security Margins & Hardening Tests
# =============================================================================

class TestDeployedSecurityMargins:
    def test_all_13_deployed_configs_evaluated(self):
        rows = evaluate_all_deployed_hashes(save_json=False)
        assert len(rows) == len(DEPLOYED_ZK_HASHES) == 13
        by_name = {r["name"]: r for r in rows}

        # Verify Wave 5C correction on KoalaBear & Legacy BabyBear
        kb16 = by_name["Plonky3/SP1 KoalaBear P2 (t=16)"]
        assert kb16["wave5c_audit_wied_bits"] < 50.0
        assert kb16["cico_msec_cheaplunch_wied_bits"] > 120.0
        assert kb16["m_sec_lanes"] == 4

        # Verify 3 Plonky3 configs have full mid-round collapse
        assert by_name["Plonky3 BabyBear P2 (legacy t=16)"]["mid_subspace_collapse_dim"] == 3
        assert by_name["Plonky3/RISC0 BabyBear P2 (t=24)"]["mid_subspace_collapse_dim"] == 3
        assert by_name["Plonky3 KoalaBear P2 (t=24)"]["mid_subspace_collapse_dim"] == 1

        # Verify Anemoi l=2 R=14 falls below 128b under FreeLunch
        an = by_name["Anemoi BN254 (l=2, t=4)"]
        assert an["cico1_freelunch_wied_bits"] < 128.0
        assert an["delta_rounds"] == 3

        # Verify Goldilocks t=16 minimal hardening is small (+3 partial rounds, ~2% S-boxes)
        gl16 = by_name["Plonky3 Goldilocks P2 (t=16)"]
        assert gl16["delta_rounds"] == 3
        assert gl16["sbox_overhead_pct"] < 5.0

        # Verify Goldilocks t=12 is already comfortable
        assert by_name["Plonky2/3 Goldilocks P2 (t=12)"]["delta_rounds"] == 0


# =============================================================================
# 5. Lattice-Folding NTT Soundness & LLL Zero-Divisor Tests
# =============================================================================

class TestLatticeNTTSoundness:
    def test_fermat_two_square_exact_tightness_k2(self):
        for bits in (31, 64):
            q = find_prime_with_exact_splitting(bits, k=2, d=64)
            assert q % 8 == 5
            res = extract_shortest_zero_divisor_lll(64, q, k=2)
            assert res["verified_zero_divisor"] is True
            assert res["extracted_hamming_weight"] == 2
            assert abs(res["tightness_ratio_l2_over_bound"] - 1.0) < 1e-6

    def test_real_babybear_and_goldilocks_k64_short_zero_divisors(self):
        # Real BabyBear k=64: pure ternary zero-divisor (||c||_inf == 1)!
        res_bb = extract_shortest_zero_divisor_lll(64, PRIME_BABYBEAR, k=64)
        assert res_bb["verified_zero_divisor"] is True
        assert res_bb["is_ternary_zero_divisor"] is True
        assert res_bb["ls_R_inv_linf"] < 1.0
        assert res_bb["parallel_reps_for_128b_soundness"] == 6

        # Real Goldilocks k=64: ||c||_inf <= 2 (valid ternary difference!)
        res_gl = extract_shortest_zero_divisor_lll(64, PRIME_GOLDILOCKS, k=64)
        assert res_gl["verified_zero_divisor"] is True
        assert res_gl["extracted_linf_norm"] <= 2
        assert res_gl["ls_R_inv_linf"] < 1.0
        assert res_gl["parallel_reps_for_128b_soundness"] == 3

    def test_optimal_partial_splitting_thresholds_k8_and_k16(self):
        # BabyBear-class k=8 -> R_inv > 2 (100% ternary-difference invertible) & 1x rep!
        q31_8 = find_prime_with_exact_splitting(31, k=8, d=64)
        r_bb8 = extract_shortest_zero_divisor_lll(64, q31_8, k=8)
        assert r_bb8["guaranteed_ternary_diff_invertible"] is True
        assert r_bb8["parallel_reps_for_128b_soundness"] == 1
        assert r_bb8["extracted_l2_norm"] >= r_bb8["parseval_R_inv_l2"] - 1e-6

        # Goldilocks-class k=16 -> R_inv == 4.0 > 2 & 1x rep!
        q64_16 = find_prime_with_exact_splitting(64, k=16, d=64)
        r_gl16 = extract_shortest_zero_divisor_lll(64, q64_16, k=16)
        assert r_gl16["guaranteed_ternary_diff_invertible"] is True
        assert r_gl16["parallel_reps_for_128b_soundness"] == 1
        assert r_gl16["extracted_l2_norm"] >= r_gl16["parseval_R_inv_l2"] - 1e-6

    def test_live_monte_carlo_ternary_challenge_collisions_match_theory(self):
        rows = run_live_challenge_collision_verification(n_pairs=6000, seed=2026)
        by_k = {r["splitting_k"]: r for r in rows}
        # k=2 and k=4: guaranteed / practically zero collisions
        assert by_k[2]["empirical_zero_divisors"] == 0
        assert by_k[4]["empirical_zero_divisors"] == 0
        # k=16 over q=257: theory = 6.047%, empirical must be within +-1.2% (4-sigma)
        assert abs(by_k[16]["empirical_zd_prob"] - by_k[16]["theoretical_crt_zd_prob"]) < 0.012
        assert by_k[16]["empirical_zero_divisors"] > 250

    def test_deployed_lattice_folding_protocol_audit(self):
        rows = evaluate_deployed_lattice_folding_protocols()
        by_name = {r["name"]: r for r in rows}
        assert by_name["LaBRADOR (base, kappa=16, k=2)"]["guaranteed_challenge_diff_invertible"] is True
        assert by_name["Greyhound PCS (kappa=16, k=2)"]["guaranteed_challenge_diff_invertible"] is True
        assert by_name["LatticeFold Goldilocks (naive k=64)"]["single_challenge_soundness_bits"] == 58.0
        assert by_name["LatticeFold+ Goldilocks (hardened k=16)"]["guaranteed_challenge_diff_invertible"] is True
        assert by_name["LatticeFold BabyBear (naive k=64)"]["single_challenge_soundness_bits"] < 26.0
        assert by_name["LatticeFold BabyBear-class (hardened k=8)"]["guaranteed_challenge_diff_invertible"] is True


# =============================================================================
# 6. Symbolic Proofs & Programmatic Adversarial Self-Audit Tests
# =============================================================================

class TestSymbolicProofsAndAdversarialAudit:
    def test_all_four_sympy_symbolic_proofs(self):
        proofs = verify_symbolic_proofs()
        assert len(proofs) == 4
        assert all(p["verified"] is True for p in proofs.values())

    def test_full_adversarial_self_audit_passes(self):
        # Use precomputed JSON artifacts if present to avoid redundant 64D LLL runtime,
        # else compute live!
        emp_p = Path("results/zk_empirical_dreg_and_freelunch.json")
        dep_p = Path("results/zk_deployed_security_margins.json")
        lat_p = Path("results/lattice_ntt_soundness.json")
        emp = json.loads(emp_p.read_text()) if emp_p.exists() else None
        dep = json.loads(dep_p.read_text()) if dep_p.exists() else None
        lat = json.loads(lat_p.read_text()) if lat_p.exists() else None
        rep = run_adversarial_self_audit(emp, dep, lat, save_json=False)
        assert rep["all_symbolic_proofs_verified"] is True
        assert rep["all_adversarial_audits_passed"] is True
        assert len(rep["adversarial_audits"]) == 7
