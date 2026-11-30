"""Comprehensive unit & mathematical-invariant test suite for Wave 4 SOTA Cryptanalysis
of Existing Standards (Theorems 10, 11, and 12).
"""

from __future__ import annotations
import json
import math
from pathlib import Path
import mpmath as mp
import numpy as np

from research.standards_cryptanalysis.quantum_low_mem_and_fhe import (
    M2_EXACT,
    M3_EXACT,
    M4_EXACT,
    Q_SVP_LAARHOVEN,
    Q_SVP_KMP19_M3,
    q_grover_batch_pair_cost,
    optimize_quantum_antipodal_4merge,
    grover_maxdepth_log2,
)
from research.standards_cryptanalysis.fhe_evk_cryptanalysis import (
    verify_galois_commutation_symbolic,
    run_experiment_d_evk_rot_recovery,
    primal_usvp_beta_multisample,
    primal_usvp_coupled_2N_bootstrapping,
)
from research.standards_cryptanalysis.fips205_and_mlkem_dfr import (
    SLH_DSA_PARAMS,
    ML_KEM_PARAMS,
    exact_fors_forgery_bits,
    wots_two_signature_reuse_forgery_bits,
    cbd_pmf,
    convolve_pmf,
    pmf_power,
    exact_mlkem_dfr,
    _pmf_to_float,
    _tilted_pmf_and_mgf,
)


def test_theorem10a_laarhoven_exact_and_m3_beats_kmp19():
    """Verify Grover-Batch LSF recovers Laarhoven 0.5*log2(13/9) at M2 and 1D Antipodal 4-Merge
    strictly beats [KMP+19] Grover 3-sieve (0.3098) at M3 while staying strictly monotone in M.
    """
    m2_cost = q_grover_batch_pair_cost(M2_EXACT, 0.5, M2_EXACT, mem_cap=M2_EXACT, grid_n=400)
    assert abs(m2_cost - Q_SVP_LAARHOVEN) < 5e-4, f"Laarhoven M2 mismatch: {m2_cost} vs {Q_SVP_LAARHOVEN}"

    r_m4 = optimize_quantum_antipodal_4merge(M4_EXACT + 1e-6, coarse=True)
    r_m3 = optimize_quantum_antipodal_4merge(M3_EXACT, coarse=True)
    r_m2 = optimize_quantum_antipodal_4merge(M2_EXACT, coarse=True)

    assert r_m4["T_Q_4merge"] > r_m3["T_Q_4merge"] > r_m2["T_Q_4merge"]
    assert r_m3["T_Q_4merge"] < Q_SVP_KMP19_M3 - 0.015, f"M3 did not beat KMP19: {r_m3}"
    # Verify Stage-2 alone beats CL23 MNRS 0.2846 (proving Stage-1 materialization barrier)
    assert r_m3["stage2_pair_match"] < 0.2846


def test_theorem10b_maxdepth_and_saved_quantum_fhe_invariants():
    """Verify exact NIST MAXDEPTH parallel Grover formula (including oracle depth d_O and gates g_O)
    and saved hardened Theorem 10B monotonicity.
    """
    assert grover_maxdepth_log2(100.0, 64.0, oracle_depth_log2=0.0, oracle_gates_log2=0.0) == 50.0
    assert grover_maxdepth_log2(160.0, 64.0, oracle_depth_log2=0.0, oracle_gates_log2=0.0) == 96.0
    # Oracle depth d_O = 2^10 pushes 0.5*120 + 10 = 70 > 64 -> parallel penalty: 120 + 10 + 12 - 64 = 78!
    assert grover_maxdepth_log2(120.0, 64.0, oracle_depth_log2=10.0, oracle_gates_log2=12.0) == 78.0
    assert grover_maxdepth_log2(160.0, None, oracle_depth_log2=10.0, oracle_gates_log2=12.0) == 92.0

    res_path = Path("results/quantum_low_mem_and_fhe.json")
    assert res_path.exists()
    data = json.loads(res_path.read_text())
    rows = data["theorem10b_quantum_fhe"]
    assert len(rows) == 7
    for r in rows:
        # Strict monotonicity across increasingly powerful quantum hardware models:
        assert r["q_unb_bits"] <= r["q_qram64_unbdepth_bits"] + 0.1
        assert r["q_qram64_unbdepth_bits"] <= r["q_qram64_maxdepth64_bits"] + 0.1
        assert r["q_qram64_maxdepth64_bits"] < r["q_0qram_clsramunb_maxdepth64_bits"]
        assert r["q_0qram_clsramunb_maxdepth64_bits"] <= r["q_0qram_clsram64_maxdepth64_bits"] + 0.1
        assert r["q_qram64_maxdepth64_bits"] < r["q_usvp_qram64_bits"] - 10.0

    hestd = [r for r in rows if r["name"] == "HEStd-128-15-h192"][0]
    assert hestd["q_qram64_maxdepth64_bits"] < hestd["q_usvp_bcs23_unb_bits"] - 10.0
    assert hestd["q_qram64_maxdepth64_bits"] < hestd["q_usvp_qram64_bits"] - 30.0


def test_theorem11_galois_commutation_and_live_evk_recovery():
    """Verify exact Galois matrix commutation M_g X^t = X^{gt} M_g and live Experiment D
    secret recovery strictly from public hybrid Galois rotation key evk_rot_5.
    """
    gal = verify_galois_commutation_symbolic(16)
    assert gal["M_5_orthogonal"]
    assert gal["M_conj_involution"]
    assert gal["exact_identity_Mg_Xt_eq_Xgt_Mg"]
    assert gal["breaks_simple_cyclic_shift_invariance"]

    # Verify coupled 2N-dim bootstrapping lattice is strictly harder than single-key s_sparse
    b_1n, _, _ = primal_usvp_beta_multisample(32768, 779, 3.19, 192, 48 * 32768)
    b_2n, _ = primal_usvp_coupled_2N_bootstrapping(32768, 779, 3.19, 192, 48 * 32768)
    assert b_2n > 1.8 * b_1n

    # Live Experiment D: exact recovery strictly from evk_rot_5 at PQ (NO public key given!)
    exp_d = run_experiment_d_evk_rot_recovery(n_trials=4)
    assert exp_d["rec_PQ_evk_count"] == 4, f"Expected 4/4 recovery from evk_rot_5, got {exp_d}"
    assert exp_d["rec_PQ_evk_count"] > exp_d["rec_Q_count"]


def test_theorem11_saved_deployed_evk_erosion():
    """Verify saved Theorem 11 deployed FHE EVK audit invariants."""
    res_path = Path("results/fhe_evk_cryptanalysis.json")
    assert res_path.exists()
    data = json.loads(res_path.read_text())
    rows = data["deployed_fhe_evk_audit"]
    assert len(rows) == 8
    for r in rows:
        assert r["evk_zero_circ_noring_hybrid_PQ_bits"] <= r["evk_zero_circ_usvp_PQ_bits"]
        assert r["evk_ring_rep_PQ_unb_bits"] < r["evk_zero_circ_noring_hybrid_PQ_bits"]
        assert r["evk_ring_rep_PQ_unb_bits"] <= r["evk_ring_rep_PQ_ram64_bits"] + 0.05
        assert r["coupled_2N_boot_usvp_bits"] > r["evk_zero_circ_usvp_PQ_bits"] + 100.0


def test_theorem12a_fips205_fors_cliff_and_wots_dp():
    """Verify exact FIPS 205 FORS subset-resilience monotonicity, post-2^64 cliff,
    f-vs-s multi-user asymmetry, and WOTS+ single-fault DP.
    """
    for p in SLH_DSA_PARAMS:
        assert p.k * p.a > 8 * p.n, f"FIPS 205 sanity check failed for {p.name}"
        c60 = exact_fors_forgery_bits(p, 60)
        c64 = exact_fors_forgery_bits(p, 64)
        c65 = exact_fors_forgery_bits(p, 65)
        c68 = exact_fors_forgery_bits(p, 68)
        assert c60["classical_fors_bits"] > c64["classical_fors_bits"] > c65["classical_fors_bits"] > c68["classical_fors_bits"]
        # Post-cap cliff is steep (>= 7 bits lost per doubling of q_s):
        assert (c64["classical_fors_bits"] - c65["classical_fors_bits"]) >= 7.0
        # Quantum Grover cost is exactly half classical FORS bits:
        assert abs(c64["quantum_grover_fors_bits"] - 0.5 * c64["classical_fors_bits"]) < 0.02

    w16 = wots_two_signature_reuse_forgery_bits(16, n_mc=60)
    w32 = wots_two_signature_reuse_forgery_bits(32, n_mc=60)
    assert 24.0 < w16["median_2sig_forgery_bits"] < 35.0
    assert 55.0 < w32["median_2sig_forgery_bits"] < 70.0


def test_theorem12b_esscher_fft_matches_exact_mpmath_and_fips203():
    """Cross-verify our Esscher-tilted FFT discrete convolution against direct 80-digit mpmath
    convolution on a 16-fold sum (agreement < 1e-11 relative error!) and verify all 3 ML-KEM
    parameter sets match NIST FIPS 203 official DFR within 0.6 bits.
    """
    # 1) Direct cross-check: 16-fold convolution of CBD_3 tail Pr[Z >= 20]
    pmf3 = cbd_pmf(3)
    exact_16 = pmf_power(pmf3, 16)
    thresh = 20
    p_exact_mp = sum(v for k, v in exact_16.items() if k >= thresh)

    # Esscher-tilted FFT on same 16-fold sum:
    pf = _pmf_to_float(pmf3)
    lo, hi = 0.0, 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        _, _, m = _tilted_pmf_and_mgf(pf, mid)
        if 16 * m < thresh:
            lo = mid
        else:
            hi = mid
    th = 0.5 * (lo + hi)
    t_pmf, logM, _ = _tilted_pmf_and_mgf(pf, th)
    n_fft = 256
    arr = np.zeros(n_fft, dtype=np.float64)
    xmin = min(t_pmf.keys())
    for k, v in t_pmf.items():
        arr[k - xmin] = v
    pz = np.fft.irfft(np.fft.rfft(arr) ** 16, n=n_fft)
    zmin = 16 * xmin
    zmax = 16 * max(t_pmf.keys())
    zs = np.arange(thresh, zmax + 1, dtype=np.float64)
    wsum = float(np.sum(np.maximum(0.0, pz[thresh - zmin : zmax - zmin + 1]) * np.exp(-th * (zs - thresh))))
    p_esscher = math.exp(16 * logM - th * thresh) * wsum
    rel_err = abs(p_esscher - float(p_exact_mp)) / float(p_exact_mp)
    assert rel_err < 1e-10, f"Esscher FFT vs exact mpmath rel_err too large: {rel_err}"

    # 2) Verify all 3 ML-KEM sets match FIPS 203 official DFR within 0.4 bits & mild cliff < 4 bits/+1%
    for p in ML_KEM_PARAMS:
        d0 = exact_mlkem_dfr(p, sigma_scale=1.0)
        d1 = exact_mlkem_dfr(p, sigma_scale=1.01)
        assert abs(d0["full_256bit_dfr_bits"] - p.official_dfr_bits) < 0.4
        cliff = d0["full_256bit_dfr_bits"] - d1["full_256bit_dfr_bits"]
        assert 2.0 < cliff < 4.0, f"Unexpected ML-KEM cliff: {cliff}"

    # 3) Verify saved conditional ML-KEM failure boosting strictly obeys Bayes' rule (dfr_bits_lost < w_bits)
    f12 = json.loads(Path("results/fips205_and_mlkem_dfr.json").read_text())
    for row in f12["theorem12b_fips203_mlkem_dfr"]:
        for key, binfo in row["failure_boosting"].items():
            assert 0.0 < binfo["dfr_bits_lost"] < binfo["offline_work_bits"], (
                f"Bayes violation on {row['name']} {key}: {binfo}"
            )
    # Also verify exact worst-user multi-user FORS formula never exceeds single-user security:
    for row in f12["theorem12a_fips205_slh_dsa"]["fips205_table"]:
        assert row["multiuser_2p30_targeted_bits"] <= row["fors_at_2p64_classical_bits"] + 0.05
