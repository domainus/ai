"""Tests for GNFS v2 Franke-Kleinjung bucket sieve, signed-tree sqrt, Kleinjung (1,4), and crossover report."""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import pytest
from sympy import integer_nthroot, nextprime

from research.factoring.classical_titans_lab import _make_primitive, exact_poly_resultant, gnfs_base_m_poly
from research.factoring.gnfs_engine import (
    _is_irreducible_over_q_small,
    bench_alg_sqrt_ablation_c,
    gnfs_factor,
    kleinjung_deg4_evolved,
    montgomery_two_quadratics_evolved,
    test_alg_sqrt_standalone_c as run_alg_sqrt_standalone_c,
    test_fk_enum_c as run_fk_enum_c,
)
from research.factoring.math_utils import generate_balanced_semiprime, verify_factorization

ROOT = Path(__file__).resolve().parents[1]


def test_fk_lattice_enum_parity_200_cases():
    rng = random.Random(202611)
    cases: list[tuple[int, int, int, int]] = []
    for i_q, j_q in ((512, 64), (1024, 192), (2048, 256)):
        w = 2 * i_q
        for p in (int(nextprime(w)), int(nextprime(w + 73)), int(nextprime(45000))):
            for rh in (0, 1, p // 2, p - 1):
                cases.append((p, rh, i_q, j_q))
    while len(cases) < 220:
        i_q = rng.choice((512, 1024, 2048))
        j_q = rng.choice((64, 128, 256))
        p = int(nextprime(rng.randint(2 * i_q, 180000)))
        rh = rng.randrange(0, p)
        cases.append((p, rh, i_q, j_q))

    for p, rh, i_q, j_q in cases:
        w = 2 * i_q
        got = set(run_fk_enum_c(p, rh, i_q, j_q, max_out=32768))
        exp: set[tuple[int, int]] = set()
        for j in range(1, j_q + 1):
            x0 = (i_q + rh * j) % p
            for x in range(x0, w, p):
                exp.add((x, j))
        assert got == exp, f"FK parity mismatch for p={p}, rh={rh}, I_q={i_q}, J_q={j_q}"


@pytest.mark.parametrize("bits", [128, 160, 224, 256])
def test_alg_sqrt_standalone_and_ablation_deg234_to_256b(bits: int):
    n, _, _ = generate_balanced_semiprime(bits, random.Random(9100 + bits))
    pairs: list[tuple[int, int]] = []
    for k in range(1, 201):
        b = (k % 29) + 1
        a = k * 37 + 5
        while math.gcd(a, b) != 1:
            a += 1
        pairs.extend([(a, b), (a, b)])

    p2 = montgomery_two_quadratics_evolved(n, n_primes=60, b_alpha=80)
    f2 = _make_primitive(p2["f"])
    m2 = int(p2["m"])
    assert run_alg_sqrt_standalone_c(n, f2, m2, pairs, b_alg_hint=2000) is not None
    ab2 = bench_alg_sqrt_ablation_c(n, f2, m2, pairs, b_alg_hint=2000)
    assert ab2["ok"] and ab2["match_ok"]
    assert ab2["hensel_ms"] < 250.0
    assert ab2["mont_ms"] < 50.0

    for deg in (3, 4):
        m_d, _ = integer_nthroot(n, deg)
        tmp = n
        f_d: list[int] = []
        for _ in range(deg + 1):
            f_d.append(tmp % m_d)
            tmp //= m_d
        assert tmp == 0 and f_d[-1] != 0
        assert run_alg_sqrt_standalone_c(n, f_d, m_d, pairs, b_alg_hint=2000) is not None
        ab_d = bench_alg_sqrt_ablation_c(n, f_d, m_d, pairs, b_alg_hint=2000)
        assert ab_d["ok"]
        assert ab_d["hensel_ms"] < 250.0


def test_kleinjung_deg4_evolved_irreducible_and_norm():
    for bits in (160, 256):
        n, _, _ = generate_balanced_semiprime(bits, random.Random(9300 + bits))
        p4 = kleinjung_deg4_evolved(n)
        f4 = _make_primitive(p4["f"])
        g4 = _make_primitive(p4["g"])
        assert len(f4) == 5 and f4[4] != 0
        assert len(g4) == 2
        assert p4["skew"] > 1.0
        assert _is_irreducible_over_q_small(f4)
        assert abs(exact_poly_resultant(g4, f4)) == n
        if bits == 256:
            pb = gnfs_base_m_poly(n, degree=3)
            pm = montgomery_two_quadratics_evolved(n, n_primes=60)
            assert p4["score"] < pb["score"]
            assert p4["score"] < pm["score"]


@pytest.mark.parametrize("bits", [96, 128])
def test_gnfs_v2_end_to_end_mont_and_kleinjung_96b_128b(bits: int):
    n, _, _ = generate_balanced_semiprime(bits, random.Random(9400 + bits))
    for mode, use_mont in (("montgomery_22_sq", False), ("montgomery_22_sq", True), ("kleinjung_14_sq", False)):
        res = gnfs_factor(n, mode=mode, timeout_s=20.0, use_mont_sqrt=use_mont)
        assert res.solved, f"Failed {bits}b {mode} use_mont={use_mont}"
        assert verify_factorization(n, res.factors)


def test_gnfs_crossover_json_and_report_integrity():
    jpath = ROOT / "results" / "factoring_gnfs_crossover.json"
    rpath = ROOT / "reports" / "factoring_gnfs_crossover_report.html"
    assert jpath.exists(), "Missing results/factoring_gnfs_crossover.json"
    assert rpath.exists(), "Missing reports/factoring_gnfs_crossover_report.html"

    data = json.loads(jpath.read_text())
    assert set(("meta", "sqrt_ablation", "poly_ladder", "siqs_vs_gnfs_crossover")) <= set(data.keys())

    ab = data["sqrt_ablation"]
    assert ab["baseline_580caf6_ref"]["t_sqrt_ms"] == 14526.0
    assert len(ab["synthetic_paired"]) >= 24
    assert all((r["deg"] != 2 or r["match_ok"]) for r in ab["synthetic_paired"])
    assert any(r["bits"] == 160 and not r["use_mont_sqrt"] and r["solved"] and r["t_sqrt_ms"] < 250.0 for r in ab["real_dependency_ablation"])

    poly_rows = data["poly_ladder"]["rows"]
    assert len(poly_rows) >= 8 and poly_rows[-1]["bits"] == 300
    assert poly_rows[-1]["kleinjung_14"]["skewed_log2_norm_sum"] < poly_rows[-1]["montgomery_22"]["skewed_log2_norm_sum"]

    xover = data["siqs_vs_gnfs_crossover"]
    k14_solved = [r for r in xover["solvers"]["gnfs_kleinjung_14_sq"] if r["solve_rate"] > 0.0]
    assert max(r["bits"] for r in k14_solved) >= 256

    html = rpath.read_text()
    assert "<svg" in html
    assert "var(--card)" in html and "var(--foreground)" in html
    assert not re.search(r"\b100vh\b|\d+vh\b", html)
    assert "height: 100%" not in html and "height:100%" not in html
