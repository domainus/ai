"""Comprehensive unit & mathematical-invariant test suite for Wave 5 SOTA Cryptanalysis
(Theorems 13, 14, 15, and 16 + Live Experiments E, F, G, and Toy LLL Zero-Divisor Extraction).
"""

from __future__ import annotations
import json
import math
from pathlib import Path

from research.standards_cryptanalysis.tfhe_and_threshold_fhe import (
    verify_theorem13_symbolic,
    run_experiment_e_threshold_fhe_ols,
)
from research.standards_cryptanalysis.quantum_mnrs_4merge_walk import (
    verify_asymmetric_outer_cap_kkt_symbolic,
    verify_omitted_update_fallacy_at_m2,
)
from research.standards_cryptanalysis.zk_poseidon_and_lattice_snarks import (
    run_experiment_f_poseidon2_subspace_skip,
    run_toy_lll_ntt_zero_divisor_extraction,
)
from research.standards_cryptanalysis.code_based_pqc_head_to_head import (
    run_experiment_g_bike_bgf_weak_key_dfr,
)


def test_theorem13_symbolic_and_live_experiment_e_ols_phase_transition():
    """Verify exact TUniform variance, OLS tau* factor 8, binary coset gain, and live
    Experiment E threshold-FHE OLS recovery phase transition at tau = tau*.
    """
    sym = verify_theorem13_symbolic()
    assert sym["tuniform_exact_checks"]["b=0"]["exact_var"] == "1/2"
    assert sym["tuniform_exact_checks"]["b=1"]["exact_var"] == "3/2"
    assert sym["binary_coset_gain_bits_per_coord"] == 0.5

    data = json.loads(Path("results/tfhe_and_threshold_fhe.json").read_text())
    tfhe = {r["name"]: r for r in data["theorem13a_tfhe_binfhe_audit"]}
    # Binary TFHE-rs gets strict positive coset centering gain; zero-mean OpenFHE gets 0
    assert tfhe["TFHE-rs v1.0 LWE (n=879)"]["beta_gain_coset"] >= 10
    assert tfhe["OpenFHE BinFHE STD128 LWE"]["beta_gain_coset"] == 0
    assert tfhe["OpenFHE BinFHE STD128 RGSW"]["bits_coset_unb"] < 120.0

    # Live Experiment E: verify sharp transition 0.25x -> 1.00x/1.50x
    exp_e = run_experiment_e_threshold_fhe_ols(N=32, n_trials_per_pt=4)
    for grp in exp_e["results"]:
        sw = {s["tau_multiplier"]: s["exact_hits"] for s in grp["sweep"]}
        assert sw[1.5] == 4, f"Expected 4/4 exact share recovery at 1.5*tau*, got {sw}"
        assert sw[1.0] >= sw[0.25]


def test_theorem14_kkt_omitted_update_fallacy_and_barrier():
    """Verify unequal-cap KKT proof, U=1 omitted-update fallacy at M2 (<0.2563!), and exact
    M3 barrier proving neither Product-Johnson MNRS 4-Merge nor unequal-cap non-mat beats ECGH+25.
    """
    kkt = verify_asymmetric_outer_cap_kkt_symbolic()
    assert kkt["equal_cap_reduction_exact"]

    cal = verify_omitted_update_fallacy_at_m2()
    assert cal["violates_BCS23_0.2563"]
    assert abs(cal["grover_batch_laarhoven_M2"] - cal["exact_laarhoven_0.5_log2_13_9"]) < 5e-4

    data = json.loads(Path("results/quantum_mnrs_4merge_walk.json").read_text())
    v = data["verdict"]
    assert not v["beats_ECGH25_0.2846_at_M3"]
    assert v["mnrs_4merge_at_M3"] > 0.2846
    assert v["asym_nonmat_lb_at_M3"] > 0.290


def test_theorem15_poseidon2_experiment_f_and_ntt_zero_divisor():
    """Verify live Experiment F exact partial-round subspace skipping (degree 1 vs 9/27)
    and live Toy LLL short zero-divisor extraction in a fully-splitting NTT ring.
    """
    exp_f = run_experiment_f_poseidon2_subspace_skip()
    assert exp_f["exact_affine_collapse_verified"]
    assert exp_f["distinct_sbox_inputs_round0_1_2"] == [1, 1, 1]
    assert exp_f["observed_degree_after_2_partial_rounds"] == 1
    assert exp_f["observed_degree_after_3_partial_rounds"] == 1

    zd = run_toy_lll_ntt_zero_divisor_extraction()
    assert zd["non_invertible_verified"]
    assert zd["eval_at_omega_mod_q"] == 0
    assert zd["linf_norm"] <= 2

    data = json.loads(Path("results/zk_poseidon_and_lattice_snarks.json").read_text())
    p2 = {r["name"]: r for r in data["theorem15a_poseidon2_audit"]}
    assert p2["BabyBear-P2 (Plonky3 legacy)"]["partial_rounds_fully_skipped"]
    assert not p2["BabyBear-P2 (Plonky3 hardened)"]["partial_rounds_fully_skipped"]

    sn = {r["name"]: r for r in data["theorem15b_lattice_snarks_audit"]}
    assert sn["LaBRADOR (base kappa=16, b=2^22)"]["guaranteed_nonzero_invertibility"]
    assert not sn["LatticeFold (Goldilocks NTT)"]["guaranteed_nonzero_invertibility"]
    assert not sn["LatticeFold (BabyBear NTT, b=2^22)"]["guaranteed_nonzero_invertibility"]


def test_theorem16_code_pqc_symmetry_and_experiment_g_bgf_weak_keys():
    """Verify BIKE KeyRec (full r) < BIKE MsgRec (sqrt r), Classic McEliece 460896 margin
    drop, and live Experiment G QC-MDPC BGF weak-key DFR amplification (>= 10x).
    """
    data = json.loads(Path("results/code_based_pqc_head_to_head.json").read_text())
    rows = {r["name"]: r for r in data["theorem16a_code_pqc_head_to_head"]}
    for lvl in ("L1", "L3", "L5"):
        assert rows[f"BIKE-{lvl} (KeyRec)"]["best_cls_ram64_bits"] < rows[f"BIKE-{lvl} (MsgRec)"]["best_cls_ram64_bits"]
    assert rows["McEliece-460896"]["best_cls_ram64_bits"] < 185.0
    assert rows["McEliece-8192128"]["best_cls_ram64_bits"] > 280.0

    exp_g = run_experiment_g_bike_bgf_weak_key_dfr(r=131, d_blk=7, t_err=5, n_trials=200)
    assert exp_g["weak_type1_keys"]["empirical_dfr"] > 10.0 * max(1e-6, exp_g["normal_keys"]["empirical_dfr"])
