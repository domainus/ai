"""Tests for Option B (APEX-SIQS Turbo C99+OpenMP) and Option C (Quantum/PQ Lattice Security Lab)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

from research.factoring.math_utils import generate_balanced_semiprime, verify_factorization
from research.factoring.pq_quantum_lab import (
    KYBER_Q,
    _sample_lwe_instance,
    _solve_linear_mod_p,
    core_svp_primal_usvp,
    lwe_primal_usvp_attack,
    lwe_side_channel_linear_hints_attack,
    ml_kem_vs_rsa_security_table,
    quantum_factoring_resource_comparison,
)
from research.factoring.siqs_turbo import NATIVE_SIQS_TURBO_AVAILABLE, apex_siqs_turbo


def test_apex_siqs_turbo_factors_96_to_160b() -> None:
    """APEX-SIQS Turbo factors balanced semiprimes cleanly including OpenMP GF(2) path (160b)."""
    assert NATIVE_SIQS_TURBO_AVAILABLE
    for idx, bits in enumerate((96, 120, 144, 160)):
        n, _, _ = generate_balanced_semiprime(bits, random.Random(9851 + bits * 100 + idx % 3))
        res = apex_siqs_turbo(n, timeout_s=15.0)
        assert res.solved, (bits, res)
        assert verify_factorization(n, res.factors)
        assert res.stats["backend"] == "c99_gmp_openmp"


def test_apex_siqs_turbo_1t_vs_4t_consistency() -> None:
    """Single-thread and 4-thread Turbo runs yield identical verified prime factors."""
    n, _, _ = generate_balanced_semiprime(128, random.Random(9805))
    r1 = apex_siqs_turbo(n, timeout_s=15.0, n_threads=1)
    r4 = apex_siqs_turbo(n, timeout_s=15.0, n_threads=4)
    assert r1.solved and r4.solved
    assert verify_factorization(n, r1.factors)
    assert verify_factorization(n, r4.factors)
    assert r1.factors == r4.factors
    assert r1.stats["n_threads"] == 1
    assert 1 <= r4.stats["n_threads"] <= 4


def test_quantum_factoring_resource_comparison() -> None:
    """Analytic literature resource estimator stays monotonic and positive across 512..4096b."""
    res = quantum_factoring_resource_comparison((512, 1024, 2048, 4096))
    assert res["model_type"] == "analytic_literature_estimate"
    rows = res["rows"]
    assert [r["rsa_bits"] for r in rows] == [512, 1024, 2048, 4096]
    for prev, curr in zip(rows, rows[1:]):
        assert curr["shor_gidney_2021"]["logical_qubits"] > prev["shor_gidney_2021"]["logical_qubits"]
        assert curr["shor_gidney_2021"]["total_gates"] > prev["shor_gidney_2021"]["total_gates"]
        assert curr["ragavan_vaikuntanathan_2024"]["total_gates"] > prev["ragavan_vaikuntanathan_2024"]["total_gates"]
        assert curr["gate_advantage_regev_vs_shor"] > prev["gate_advantage_regev_vs_shor"] > 1.0
        assert curr["gate_advantage_rv24_vs_shor"] > prev["gate_advantage_rv24_vs_shor"] > 1.0


def test_ml_kem_core_svp_and_rsa_security_table() -> None:
    """FIPS 203 ML-KEM Core-SVP estimates match expected ranges and contrast with 0-bit quantum RSA."""
    c512 = core_svp_primal_usvp(512, KYBER_Q, math.sqrt(1.5), m_max=512)
    c768 = core_svp_primal_usvp(768, KYBER_Q, math.sqrt(1.0), m_max=768)
    c1024 = core_svp_primal_usvp(1024, KYBER_Q, math.sqrt(1.0), m_max=1024)
    assert 380 <= c512["beta"] <= 430
    assert 600 <= c768["beta"] <= 660
    assert 840 <= c1024["beta"] <= 920

    tbl = ml_kem_vs_rsa_security_table()["rows"]
    by_name = {r["scheme"]: r for r in tbl}
    assert by_name["RSA-2048"]["quantum_bits"] == 0.0
    assert by_name["RSA-4096"]["quantum_bits"] == 0.0
    assert by_name["ML-KEM-768 (Kyber)"]["quantum_bits"] > 150.0


def test_lwe_primal_usvp_lll_bkz_and_secure_control() -> None:
    """C99 LLL/BKZ cracks toy/borderline LWE instances while clean n=96 stays secure against LLL."""
    # Toy n=40 CBD cracked directly by C99 LLL
    A_toy, s_toy, _, b_toy = _sample_lwe_instance(40, 52, q=KYBER_Q, mode="cbd", eta=3, seed=9901)
    r_toy = lwe_primal_usvp_attack(A_toy, b_toy, q=KYBER_Q, sigma=math.sqrt(1.5), beta=0)
    assert r_toy["solved"] and r_toy["s"] == s_toy

    # Borderline Gaussian noise sigma=9.0 on n=32, m=42 cracked by C99 BKZ-20
    A_b, s_b, _, b_b = _sample_lwe_instance(32, 42, q=KYBER_Q, mode="gauss", sigma=9.0, seed=9951 + 300)
    r_b = lwe_primal_usvp_attack(A_b, b_b, q=KYBER_Q, sigma=9.0, beta=20, max_tours=3)
    assert r_b["solved"] and r_b["s"] == s_b

    # Clean n=96 CBD LWE resists C99 LLL
    A_clean, _, _, b_clean = _sample_lwe_instance(96, 108, q=KYBER_Q, mode="cbd", eta=3, seed=9951 + 700)
    r_clean = lwe_primal_usvp_attack(A_clean, b_clean, q=KYBER_Q, sigma=math.sqrt(1.5), beta=0)
    assert r_clean["solved"] is False


def test_lwe_side_channel_linear_hints_and_duplicate_row_resilience() -> None:
    """RREF modular hint elimination + LLL breaks n=88 LWE even if one hint row duplicates A[0]."""
    A, s_t, _, b = _sample_lwe_instance(88, 100, q=KYBER_Q, mode="cbd", eta=3, seed=9951 + 500)
    rng = random.Random(9951 + 550)
    H = [[rng.randrange(KYBER_Q) for _ in range(88)] for _ in range(32)]
    H[0] = A[0][:]  # intentionally force reduced row 0 of A_red to vanish
    ell = [sum(hrow[j] * s_t[j] for j in range(88)) % KYBER_Q for hrow in H]

    res = lwe_side_channel_linear_hints_attack(A, b, H, ell, q=KYBER_Q, sigma=math.sqrt(1.5))
    assert res["solved"]
    assert res["reduced_n"] == 56
    assert res["s"] == s_t


def test_mlkem512_nonce_reuse_linear_solve() -> None:
    """Vectorized GF(3329) solver recovers exact 512-dim ephemeral vector under nonce/error reuse."""
    n_dim = 512
    np_rng = np.random.default_rng(9951 + 600)
    A1 = np_rng.integers(0, KYBER_Q, size=(540, n_dim), dtype=np.int64)
    A2 = np_rng.integers(0, KYBER_Q, size=(540, n_dim), dtype=np.int64)
    r_vec = (
        np_rng.integers(0, 2, size=(n_dim, 3)).sum(axis=1)
        - np_rng.integers(0, 2, size=(n_dim, 3)).sum(axis=1)
    ).astype(np.int64)
    e_vec = (
        np_rng.integers(0, 2, size=(540, 3)).sum(axis=1)
        - np_rng.integers(0, 2, size=(540, 3)).sum(axis=1)
    ).astype(np.int64)
    b1 = (A1 @ r_vec + e_vec) % KYBER_Q
    b2 = (A2 @ r_vec + e_vec) % KYBER_Q
    rec = _solve_linear_mod_p((A1 - A2) % KYBER_Q, (b1 - b2) % KYBER_Q, KYBER_Q)
    assert rec == r_vec.tolist()


def test_turbo_and_pq_json_and_report_integrity() -> None:
    """Verify campaign JSON metrics (224b record, 6/6 PQ CRACKED, 0/3 SECURE) and HTML report constraints."""
    root = Path(__file__).resolve().parents[1]
    json_path = root / "results" / "factoring_turbo_and_pq.json"
    html_path = root / "reports" / "factoring_turbo_and_pq_report.html"
    assert json_path.exists() and html_path.exists()

    data = json.loads(json_path.read_text())
    opt_b = data["option_b_siqs_turbo"]
    assert opt_b["record_ladder"]["highest_bits_cracked"] == 224
    assert opt_b["record_ladder"]["falsifier"]["verdict"].startswith("FALSIFIED_")
    assert all(r["solve_rate"] == 1.0 for r in opt_b["record_ladder"]["rows"])
    h120 = next(r for r in opt_b["head_to_head"]["rows"] if r["bits"] == 120)
    assert h120["speedup_vs_v1"] > 10.0
    assert opt_b["thread_scaling"]["max_speedup"] >= 4.0

    opt_c = data["option_c_quantum_pq"]
    cliff = {r["sigma"]: r for r in opt_c["lwe_lll_vs_bkz_scaling"]["lll_vs_bkz20_noise_cliff"]}
    assert cliff[8.0]["bkz20_solved"] > cliff[8.0]["lll_solved"]
    assert cliff[9.0]["bkz20_solved"] > cliff[9.0]["lll_solved"]

    scenarios = opt_c["pq_lwe_auditor"]["scenarios"]
    assert len(scenarios) == 7
    for sc in scenarios:
        if sc["key"] == "clean_lwe_n96_control":
            assert sc["cracked"] == 0 and sc["status"] == "SECURE"
        else:
            assert sc["cracked"] == sc["trials"] == 3
            assert sc["status"] == "CRACKED"

    html = html_path.read_text()
    assert "--card" in html
    assert "vh" not in html.lower() and "height:100%" not in html.lower()
    assert "224b" in html and "ML-KEM-768" in html and "CRACKED" in html
