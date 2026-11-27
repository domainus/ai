"""Tests for Block Lanczos GF(2), APEX-SIQS Turbo v2, Native GNFS Improvements, and Ways Around GNFS."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pytest

from research.factoring.around_gnfs_lab import (
    _solve_schnorr_positive_control,
    class_group_relation_factor,
)
from research.factoring.classical_titans_lab import _make_primitive, eval_poly, exact_poly_resultant
from research.factoring.gf2_lanczos import solve_gf2_sparse_csc
from research.factoring.gnfs_engine import (
    gnfs_factor,
    montgomery_two_quadratics_evolved,
    test_alg_sqrt_standalone_c as run_alg_sqrt_standalone_c,
)
from research.factoring.math_utils import generate_balanced_semiprime, verify_factorization
from research.factoring.moonshot_nonsmooth_lab import gnfs_root_sieve_evolved_poly
from research.factoring.siqs_turbo import apex_siqs_turbo

ROOT = Path(__file__).resolve().parents[1]


def test_gf2_block_lanczos_exact_nullspace_and_sge():
    rng = np.random.default_rng(7109)
    m_rows, n_cols = 4000, 4200
    # Power-law rows + singleton/heavy rows so SGE actively merges variables
    rows_per_col: list[list[int]] = []
    for c in range(n_cols):
        idxs = rng.integers(0, 400, size=6).tolist() + rng.integers(400, m_rows, size=10).tolist()
        if c % 5 == 0:
            idxs.append(3500 + (c // 5) % 450)
        # Keep GF(2) unique parities
        parity_set: set[int] = set()
        for r in idxs:
            if r in parity_set:
                parity_set.remove(r)
            else:
                parity_set.add(r)
        rows_per_col.append(sorted(parity_set))

    col_ptr = np.zeros(n_cols + 1, dtype=np.int32)
    flat: list[int] = []
    for c, col in enumerate(rows_per_col):
        col_ptr[c] = len(flat)
        flat.extend(col)
    col_ptr[n_cols] = len(flat)
    col_rows = np.asarray(flat, dtype=np.int32)

    deps, st = solve_gf2_sparse_csc(m_rows, col_ptr, col_rows, n_threads=4)
    assert len(deps) >= 32
    assert st["n_merges"] > 0
    for dep in deps[:16]:
        assert len(dep) > 0
        row_parity: dict[int, int] = {}
        for col_idx in dep:
            for r_idx in rows_per_col[col_idx]:
                row_parity[r_idx] = row_parity.get(r_idx, 0) ^ 1
        assert not any(v != 0 for v in row_parity.values())


@pytest.mark.parametrize("bits", [120, 160, 200])
def test_apex_siqs_turbo_v2_factors_120_to_200b(bits: int):
    n, _, _ = generate_balanced_semiprime(bits, random.Random(9951 + bits))
    res = apex_siqs_turbo(n, timeout_s=35.0)
    assert res.solved is True
    assert verify_factorization(n, res.factors)
    assert int(res.stats.get("n_2lp_cycles", 0)) >= 0


def test_montgomery_two_quadratics_and_standalone_hensel_sqrt():
    base_pairs = [(17, 3), (-29, 5), (43, 7), (-61, 11), (89, 13), (-103, 17)]
    pairs = base_pairs * 2

    for bits in (96, 128, 160):
        n, _, _ = generate_balanced_semiprime(bits, random.Random(9400 + bits))
        mq = montgomery_two_quadratics_evolved(n, n_primes=60)
        m = int(mq["m"])
        f0 = mq["g"]
        f1 = mq["f"]
        assert eval_poly(f0, m) % n == 0
        assert eval_poly(f1, m) % n == 0
        assert exact_poly_resultant(f0, f1) % n == 0
        assert mq["max_coeff_bits"] <= (bits // 4) + 16

        ev = gnfs_root_sieve_evolved_poly(n, degree=3)
        for pdict in (mq, ev):
            poly = _make_primitive(pdict["f"])
            m_use = int(pdict["m"])
            d = len(poly) - 1
            cd = poly[-1]
            fh = [pow(cd, d - 1 - j) * poly[j] for j in range(d)] + [1]
            m_hat = (cd * m_use) % n
            df_hat = sum(j * fh[j] * pow(m_hat, j - 1, n) for j in range(1, d + 1)) % n
            exp_sq = pow(df_hat, 2, n)
            for a, b in base_pairs:
                exp_sq = (exp_sq * pow((cd * a - b * m_hat) % n, 2, n)) % n
            s_val = run_alg_sqrt_standalone_c(n, poly, m_use, pairs, b_alg_hint=2000)
            assert s_val is not None
            assert (s_val * s_val) % n == exp_sq


@pytest.mark.parametrize(
    "mode",
    ["base_m_line", "evolved_13_sq_1lp", "evolved_13_sq_2lp", "montgomery_22_sq", "mnfs_v2"],
)
def test_gnfs_all_five_modes_end_to_end_80b(mode: str):
    n, _, _ = generate_balanced_semiprime(80, random.Random(1080))
    res = gnfs_factor(n, mode=mode, timeout_s=10.0)
    assert res.solved is True
    assert verify_factorization(n, res.factors)


def test_gnfs_improved_modes_96b_and_montgomery_128b():
    n96, _, _ = generate_balanced_semiprime(96, random.Random(1096))
    for mode in ("evolved_13_sq_2lp", "montgomery_22_sq", "mnfs_v2"):
        res = gnfs_factor(n96, mode=mode, timeout_s=10.0)
        assert res.solved is True
        assert verify_factorization(n96, res.factors)

    n128, _, _ = generate_balanced_semiprime(128, random.Random(1128))
    r128 = gnfs_factor(n128, mode="montgomery_22_sq", timeout_s=15.0)
    assert r128.solved is True
    assert verify_factorization(n128, r128.factors)


@pytest.mark.parametrize("bits", [40, 48, 64])
def test_class_group_relation_harvesting_end_to_end_and_id_invariant(bits: int):
    n, _, _ = generate_balanced_semiprime(bits, random.Random(9301 + bits * 100))
    res = class_group_relation_factor(n, timeout_s=12.0, verify_relations=(bits <= 48))
    assert res["solved"] is True
    assert res["relations_verified_id"] is True
    fac = int(res["factor"])
    assert verify_factorization(n, {fac: 1, n // fac: 1})


def test_bkz20_schnorr_positive_control_and_audit():
    pc = _solve_schnorr_positive_control(bits=32, use_bkz_beta=20, seed=9101)
    assert pc["solved"] is True
    fac = int(pc["factor"])
    n, _, _ = generate_balanced_semiprime(32, random.Random(9101))
    assert verify_factorization(n, {fac: 1, n // fac: 1})


def test_gnfs_and_beyond_json_and_report_integrity():
    json_path = ROOT / "results" / "factoring_gnfs_and_beyond.json"
    html_path = ROOT / "reports" / "factoring_gnfs_and_beyond_report.html"
    assert json_path.exists()
    assert html_path.exists()

    data = json.loads(json_path.read_text())
    assert data["track1_siqs_v2"]["record_ladder_v2"]["highest_bits_cracked"] >= 256
    assert "montgomery_22_sq" in data["track2_gnfs_improvements"]["end_to_end_showdown"]["modes"]
    assert data["track3_around_gnfs"]["bkz20_schnorr"]["positive_control_solved"] is True
    assert data["track3_around_gnfs"]["class_group_harvesting"]["highest_bits_cracked"] >= 64

    html = html_path.read_text()
    assert "<svg" in html
    assert not re.search(r"\b\d+(?:\.\d+)?vh\b", html.lower())
    assert not re.search(r"height\s*:\s*100%", html.lower())
