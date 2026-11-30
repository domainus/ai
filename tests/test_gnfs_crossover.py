"""Tests for GNFS v2 Franke-Kleinjung bucket sieve, signed-tree sqrt, Kleinjung (1,4), and crossover report."""

from __future__ import annotations

import ctypes
import json
import math
import random
import re
from pathlib import Path

import pytest
from sympy import integer_nthroot, isprime, nextprime

from research.factoring.classical_titans_lab import _make_primitive, exact_poly_resultant, gnfs_base_m_poly
from research.factoring.gnfs_engine import (
    _ensure_compiled,
    _is_irreducible_over_q_small,
    _poly_hex_array,
    _scale_poly_for_eval,
    _select_gnfs_params,
    bench_alg_sqrt_ablation_c,
    compute_murphy_e,
    dickman_rho,
    gnfs_factor,
    gnfs_gpu_available,
    kleinjung_auto_evolved,
    kleinjung_deg4_evolved,
    kleinjung_deg5_evolved,
    kleinjung_polyselect_c,
    montgomery_two_quadratics_evolved,
    test_alg_sqrt_standalone_c as run_alg_sqrt_standalone_c,
    test_filter_c as run_filter_c,
    test_fk_avx2_c as run_fk_avx2_c,
    test_fk_enum_c as run_fk_enum_c,
    test_gpu_lanczos_parity_c as run_gpu_lanczos_parity_c,
    test_gpu_sieve_parity_c as run_gpu_sieve_parity_c,
    test_mr64_c as run_mr64_c,
    test_safegcd_rh_c as run_safegcd_rh_c,
)
from research.factoring.math_utils import generate_balanced_semiprime, verify_factorization

ROOT = Path(__file__).resolve().parents[1]


def test_fk_lattice_enum_parity_200_cases():
    rng = random.Random(202611)
    cases: list[tuple[int, int, int, int]] = []
    for i_q, j_q in ((512, 64), (1024, 192), (2048, 384), (4096, 512)):
        w = 2 * i_q
        for p in (int(nextprime(w)), int(nextprime(w + 73)), int(nextprime(45000))):
            for rh in (0, 1, p // 2, p - 1):
                cases.append((p, rh, i_q, j_q))
    while len(cases) < 236:
        i_q = rng.choice((512, 1024, 2048, 4096))
        j_q = rng.choice((64, 128, 384, 512))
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


def test_mr64_montgomery_exact_parity():
    rng = random.Random(20261128)
    candidates: list[int] = list(range(0, 64))
    candidates.extend([
        2047, 1373653, 25326001, 3215031751, 2152302898747,
        3474749660383, 341550071728321, 3825123056546413051,
        (1 << 32) - 5, (1 << 32) - 1, (1 << 32) + 15,
        (1 << 48) - 59, (1 << 63) - 25, (1 << 63) + 29, (1 << 64) - 59,
    ])
    for bits in (16, 31, 32, 33, 48, 63, 64):
        lo = 1 << (bits - 1)
        hi = (1 << bits) - 1
        for _ in range(30):
            v = rng.randint(lo, hi) | 1
            candidates.append(v)
            if v < (1 << 63):
                p = int(nextprime(rng.randint(1 << max(4, bits // 2 - 2), 1 << (bits // 2))))
                q = int(nextprime(rng.randint(1 << max(4, bits // 2 - 2), 1 << (bits // 2))))
                if p * q < (1 << 64):
                    candidates.append(p * q)

    for v in candidates:
        assert run_mr64_c(v) == bool(isprime(v)), f"gnfs_mr64 parity mismatch at {v}"


def test_cavallar_filter_and_merge_exact_nullspace():
    rng = random.Random(20260404)
    n_base = 80
    # Base core dense-ish sparse GF(2) columns with dependent closure
    base_cols: list[list[int]] = []
    for _ in range(210):
        rows = sorted(rng.sample(range(n_base), 6))
        base_cols.append(rows)

    # Inject 2-LP, 3-LP, and 4-LP chain groups sharing LP rows >= n_base
    lp_row = n_base
    cols: list[list[int]] = list(base_cols)
    # 2-way chains: pairs sharing a single LP row
    for _ in range(35):
        r = lp_row
        lp_row += 1
        c1 = sorted(rng.sample(range(n_base), 4)) + [r]
        c2 = sorted(rng.sample(range(n_base), 4)) + [r]
        cols.extend([c1, c2])
    # 3-way, 4-way, and 5-way clique merges via weight-3/4/5 LP rows
    for mult in (3, 4, 5):
        for _ in range(20):
            r = lp_row
            lp_row += 1
            hub = sorted(rng.sample(range(n_base), 3)) + [r]
            cols.append(hub)
            for _ in range(mult - 1):
                c_k = sorted(rng.sample(range(n_base), 4)) + [r]
                cols.append(c_k)
    # Singleton dead-end LP rows that Cavallar singleton removal must prune safely
    for _ in range(25):
        r = lp_row
        lp_row += 1
        cols.append(sorted(rng.sample(range(n_base), 4)) + [r])

    res = run_filter_c(lp_row, cols)
    assert res["n_merges"] > 0
    assert 0 < res["m_act"] < len(cols)
    assert res["n_vecs"] >= 8
    assert res["verified_vecs"] == res["n_vecs"]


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


def test_avx2_safegcd_rh_exact_parity():
    rng = random.Random(20260501)
    edge_primes = [3, 5, 7, 11, 1021, 65521, 524287, int(nextprime(1 << 21))]
    ps: list[int] = []
    aps: list[int] = []
    negbs: list[int] = []
    for p in edge_primes:
        for ap in (1, 2, p - 1):
            for nb in (0, 1, p - 1):
                ps.append(p)
                aps.append(ap % p or 1)
                negbs.append(nb % p)
    while len(ps) < 515:
        p = int(nextprime(rng.randint(3, (1 << 22) - 10)))
        ap = rng.randint(1, p - 1)
        nb = rng.randint(0, p - 1)
        ps.append(p)
        aps.append(ap)
        negbs.append(nb)

    # Check both non-multiple-of-8 slice sizes (13 and 515)
    for n_sub in (13, len(ps)):
        got = run_safegcd_rh_c(ps[:n_sub], aps[:n_sub], negbs[:n_sub])
        assert len(got) == n_sub
        for i in range(n_sub):
            p, ap, nb = ps[i], aps[i], negbs[i]
            exp = (nb * pow(ap, -1, p)) % p
            assert got[i] == exp, f"safegcd mismatch at idx={i}: p={p}, ap={ap}, nb={nb}, got={got[i]}, exp={exp}"


def test_fk_avx2_basis_exact_parity():
    rng = random.Random(20260502)
    for w in (1024, 2048, 4096, 8192):
        ps: list[int] = []
        rhs: list[int] = []
        for p in (int(nextprime(w + 1)), int(nextprime(w + 97)), int(nextprime(50000))):
            for rh in (1, 2, p // 2, p - 2, p - 1):
                ps.append(p)
                rhs.append(rh)
        while len(ps) < 133:
            p = int(nextprime(rng.randint(w + 1, 450000)))
            ps.append(p)
            rhs.append(rng.randint(1, p - 1))
        bases = run_fk_avx2_c(ps, rhs, w)
        assert len(bases) == len(ps)
        for p, rh, (a0, b0, a1, b1) in zip(ps, rhs, bases):
            assert 0 <= a0 < w, f"a0={a0} out of [0, {w})"
            assert 0 < -a1 < w, f"-a1={-a1} out of (0, {w})"
            assert a0 - a1 >= w, f"a0-a1={a0-a1} < {w}"
            assert a0 * b1 - a1 * b0 == p, f"det={a0*b1 - a1*b0} != {p}"
            assert (a0 - rh * b0) % p == 0, f"(a0 - rh*b0) % p != 0 for p={p}, rh={rh}"
            assert (a1 - rh * b1) % p == 0, f"(a1 - rh*b1) % p != 0 for p={p}, rh={rh}"


def test_murphy_e_and_kleinjung_deg4_deg5_e2e():
    assert dickman_rho(1.0) == 1.0
    assert abs(dickman_rho(2.0) - (1.0 - math.log(2.0))) < 1e-4
    rho_vals = [dickman_rho(float(u)) for u in range(1, 9)]
    assert all(rho_vals[i] > rho_vals[i + 1] > 0.0 for i in range(len(rho_vals) - 1))

    n256, _, _ = generate_balanced_semiprime(256, random.Random(9311))
    p4 = kleinjung_deg4_evolved(n256)
    p5 = kleinjung_deg5_evolved(n256)
    assert math.isfinite(p4["murphy_e"]) and p4["murphy_e"] > 0.0
    me_direct = compute_murphy_e(
        _make_primitive(p4["g"]),
        _make_primitive(p4["f"]),
        p4["skew"],
        b0=150000.0,
        b1=240000.0,
        area=4096.0 * 384.0,
        q_avg=350000.0,
        alpha_f=p4["alpha"],
    )
    assert math.isfinite(me_direct) and me_direct > 0.0

    f5 = _make_primitive(p5["f"])
    g5 = _make_primitive(p5["g"])
    assert len(f5) == 6 and f5[5] != 0 and len(g5) == 2
    assert _is_irreducible_over_q_small(f5)
    assert abs(exact_poly_resultant(g5, f5)) == n256
    assert math.isfinite(p5["murphy_e"]) and p5["murphy_e"] > 0.0

    for bits in (96, 128):
        n_b, _, _ = generate_balanced_semiprime(bits, random.Random(9450 + bits))
        res = gnfs_factor(n_b, mode="kleinjung_15_sq", timeout_s=25.0)
        assert res.solved, f"Failed {bits}b kleinjung_15_sq"
        assert verify_factorization(n_b, res.factors)


def test_two_level_bucket_sieve_e2e():
    lib = _ensure_compiled()
    assert lib is not None
    n, _, _ = generate_balanced_semiprime(112, random.Random(9477))
    poly = kleinjung_deg4_evolved(n)
    f0 = _make_primitive(poly["g"])
    f1 = _make_primitive(poly["f"])
    f0_arr, _k0 = _poly_hex_array(f0)
    f1_arr, _k1 = _poly_hex_array(f1)
    n_hex = format(int(n), "x").encode("ascii")
    m_hex = format(int(poly["m"]), "x").encode("ascii")

    # Both (2048, 768) => n_reg=96 and (4096, 512) => n_reg=128 trigger use_2level (n_reg > 64)
    for a_lim, b_lim in ((2048, 768), (4096, 512)):
        out_buf = ctypes.create_string_buffer(2048)
        stats_arr = (ctypes.c_double * 12)()
        rc = int(
            lib.gnfs_factor_v2_c(
                n_hex,
                ctypes.c_int(len(f0) - 1),
                f0_arr,
                ctypes.c_int(len(f1) - 1),
                f1_arr,
                m_hex,
                ctypes.c_int(1400),
                ctypes.c_int(2200),
                ctypes.c_int(1),
                ctypes.c_int(1),
                ctypes.c_int(a_lim),
                ctypes.c_int(b_lim),
                ctypes.c_double(float(poly.get("skew", 1.0))),
                ctypes.c_int(0),
                ctypes.c_int(0),
                ctypes.c_double(20.0),
                out_buf,
                ctypes.c_size_t(len(out_buf)),
                stats_arr,
            )
        )
        assert rc == 1, f"2-level bucket sieve failed for A_lim={a_lim}, B_lim={b_lim}"
        fac = int(out_buf.value.decode("ascii").strip(), 16)
        assert 1 < fac < n and n % fac == 0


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
    assert len(poly_rows) >= 11 and poly_rows[-1]["bits"] == 416
    assert poly_rows[-1]["kleinjung_14"]["skewed_log2_norm_sum"] < poly_rows[-1]["montgomery_22"]["skewed_log2_norm_sum"]
    assert "kleinjung_15" in poly_rows[-1]
    assert "kleinjung_auto" in poly_rows[-1]
    assert int(poly_rows[-1]["kleinjung_14"].get("l1", 1)) >= 1
    assert float(poly_rows[-1]["kleinjung_14"]["murphy_e"]) > 0.0
    assert float(poly_rows[-1]["kleinjung_15"]["murphy_e"]) > 0.0

    xover = data["siqs_vs_gnfs_crossover"]
    ca = xover["crossover_analysis"]
    k14_solved = [r for r in xover["solvers"]["gnfs_kleinjung_14_sq"] if r["solve_rate"] > 0.0]
    gpu_solved = [r for r in xover["solvers"]["gnfs_kleinjung_14_sq_gpu"] if r["solve_rate"] > 0.0]
    assert max(r["bits"] for r in k14_solved) >= 300
    assert max(r["bits"] for r in gpu_solved) >= 416
    assert ca["live_crossover_observed"] is True
    assert float(ca["min_gnfs_to_siqs_ratio"]) < 0.55
    assert int(ca["highest_k14_solved_bits"]) >= 300
    assert int(ca["highest_k14_gpu_solved_bits"]) >= 416
    assert "baseline_2f20bef_ref" in ca
    assert "baseline_b91ceab_ref" in ca
    assert "baseline_080bd9c_ref" in ca
    assert "baseline_a26717f_ref" in ca
    assert "baseline_4c0abf2_ref" in ca
    assert "baseline_3b72e45_ref" in ca
    assert "baseline_abb7bea_ref" in ca
    assert "baseline_2f85ca0_ref" in ca
    assert "baseline_f6a09bc_ref" in ca

    html = rpath.read_text()
    assert "<svg" in html
    assert "RSA-2048" in html
    assert "var(--card)" in html and "var(--foreground)" in html
    assert not re.search(r"\b100vh\b|\d+vh\b", html)
    assert "height: 100%" not in html and "height:100%" not in html


def test_kleinjung_polyselect_c_nonmonic_and_murphy_parity():
    n256, _, _ = generate_balanced_semiprime(256, random.Random(9451))
    p4 = kleinjung_polyselect_c(n256, degree=4)
    assert p4 is not None
    f4 = _make_primitive(p4["f"])
    g4 = _make_primitive(p4["g"])
    assert len(f4) == 5 and f4[4] != 0 and len(g4) == 2
    assert _is_irreducible_over_q_small(f4)
    assert abs(exact_poly_resultant(g4, f4)) == n256
    assert int(p4["l1"]) >= 1

    b0_p, b1_p, a_lim_p, b_lim_p = _select_gnfs_params(n256.bit_length(), "kleinjung_14_sq")
    me_py = compute_murphy_e(
        g4,
        f4,
        skew=float(p4["skew"]),
        b0=float(max(500, b0_p)),
        b1=float(max(700, b1_p)),
        area=float(max(200000, 2 * a_lim_p * b_lim_p)),
        q_avg=float(max(b1_p * 3.0, 20000.0)),
        alpha_f=float(p4["alpha"]),
        n_samples=128,
    )
    assert abs(me_py - float(p4["murphy_e"])) / max(1e-30, me_py) < 1e-4

    n128, _, _ = generate_balanced_semiprime(128, random.Random(9452))
    res = gnfs_factor(n128, mode="kleinjung_14_sq", timeout_s=25.0)
    assert res.solved, "CPU kleinjung_14_sq failed at 128b"
    assert verify_factorization(n128, res.factors)


def test_gpu_sieve_parity_and_e2e_cuda():
    assert gnfs_gpu_available(), "CUDA/NVRTC GPU unavailable"
    n112, _, _ = generate_balanced_semiprime(112, random.Random(9477))
    poly112 = kleinjung_deg4_evolved(n112)
    b0, b1, a_lim, b_lim = _select_gnfs_params(112, "kleinjung_14_sq")
    parity = run_gpu_sieve_parity_c(n112, poly112, b0, b1, a_lim, b_lim, n_sq_test=6)
    assert parity["invalid_gpu_hits"] == 0
    assert parity["cpu_surv"] > 0
    assert parity["overlap"] / parity["cpu_surv"] >= 0.99

    n128, _, _ = generate_balanced_semiprime(128, random.Random(9478))
    res = gnfs_factor(n128, mode="kleinjung_14_sq", timeout_s=25.0, use_gpu=True)
    assert res.solved, "GPU kleinjung_14_sq failed at 128b"
    assert verify_factorization(n128, res.factors)


def test_gpu_lanczos_parity_and_vram_hygiene():
    assert gnfs_gpu_available(), "CUDA/NVRTC GPU unavailable"
    for m_rows, n_cols, seed in ((10000, 10200, 9488), (20000, 20200, 9489)):
        res = run_gpu_lanczos_parity_c(m_rows, n_cols, seed=seed)
        assert res["n_vecs"] >= 32, f"Insufficient nullspace vectors for {m_rows}x{n_cols}: {res}"
        assert res["bad_rows"] == 0, f"GF(2) B*x != 0 for {m_rows}x{n_cols}: {res}"
        assert res["vram_leak_kb"] < 64.0, f"VRAM leak detected: {res}"


def test_kleinjung_2008_pool_a3_and_auto_dispatch():
    for bits in (288, 332):
        n, _, _ = generate_balanced_semiprime(bits, random.Random(9460 + bits))
        for deg in (4, 5):
            poly = kleinjung_polyselect_c(n, degree=deg)
            assert poly is not None, f"kleinjung_polyselect_c returned None at {bits}b deg={deg}"
            f = _make_primitive(poly["f"])
            g = _make_primitive(poly["g"])
            assert len(f) == deg + 1 and f[deg] != 0 and len(g) == 2
            assert _is_irreducible_over_q_small(f)
            assert abs(exact_poly_resultant(g, f)) == n
            b0_p, b1_p, a_lim_p, b_lim_p = _select_gnfs_params(bits, f"kleinjung_1{deg}_sq")
            me_py = compute_murphy_e(
                g,
                f,
                skew=float(poly["skew"]),
                b0=float(max(500, b0_p)),
                b1=float(max(700, b1_p)),
                area=float(max(200000, 2 * a_lim_p * b_lim_p)),
                q_avg=float(max(b1_p * 3.0, 20000.0)),
                alpha_f=float(poly["alpha"]),
                n_samples=128,
            )
            assert abs(me_py - float(poly["murphy_e"])) / max(1e-30, me_py) < 1e-4

    n352, _, _ = generate_balanced_semiprime(352, random.Random(9499))
    auto_p = kleinjung_auto_evolved(n352)
    assert auto_p["chosen_degree"] in (4, 5)
    assert auto_p["murphy_e_deg4"] is not None and auto_p["murphy_e_deg5"] is not None
    exp_deg = 5 if auto_p["murphy_e_deg5"] > auto_p["murphy_e_deg4"] else 4
    assert auto_p["chosen_degree"] == exp_deg

    n128, _, _ = generate_balanced_semiprime(128, random.Random(9480))
    res = gnfs_factor(n128, mode="kleinjung_auto_sq", timeout_s=25.0, use_gpu=True)
    assert res.solved, "GPU kleinjung_auto_sq failed at 128b"
    assert verify_factorization(n128, res.factors)


def test_gpu_side1_filter_parity_deg4_and_deg5():
    assert gnfs_gpu_available(), "CUDA/NVRTC GPU unavailable"
    for bits, poly_fn in ((160, kleinjung_deg4_evolved), (224, kleinjung_deg5_evolved)):
        n, _, _ = generate_balanced_semiprime(bits, random.Random(9477))
        poly = poly_fn(n)
        b0, b1, a_lim, b_lim = _select_gnfs_params(bits, "kleinjung_auto_sq")
        parity = run_gpu_sieve_parity_c(n, poly, b0, b1, a_lim, b_lim, n_sq_test=6)
        assert parity["invalid_gpu_hits"] == 0, f"Side-1 filter parity invalid hit at {bits}b: {parity}"
        assert parity["cpu_surv"] > 0
        assert parity["overlap"] / parity["cpu_surv"] >= 0.99


def test_parallel_alg_sqrt_deg4_and_deg5_large_pairs():
    n, _, _ = generate_balanced_semiprime(256, random.Random(9512))
    pairs: list[tuple[int, int]] = []
    uniq_pairs: list[tuple[int, int]] = []
    for k in range(1, 601):
        b = (k % 89) + 1
        a = ((k * 173 + 11) % 30000) - 15000
        while a == 0 or math.gcd(abs(a), b) != 1:
            a += 1
        uniq_pairs.append((a, b))
        pairs.extend([(a, b), (a, b)])
    assert len(pairs) >= 1024

    for deg, poly_fn in ((4, kleinjung_deg4_evolved), (5, kleinjung_deg5_evolved)):
        poly = poly_fn(n)
        f = _make_primitive(poly["f"])
        m_root = int(poly["m"])
        c_d = abs(f[deg])
        f_sign = -1 if f[deg] < 0 else 1
        f_hat = [0] * (deg + 1)
        f_hat[deg] = 1
        cd_pow = 1
        for j in range(deg - 1, -1, -1):
            f_hat[j] = (f_sign * f[j]) * cd_pow
            cd_pow *= c_d

        m_hat = (c_d * m_root) % n
        df_m = 0
        m_pow = 1
        for j in range(1, deg + 1):
            df_m = (df_m + j * f_hat[j] * m_pow) % n
            m_pow = (m_pow * m_hat) % n

        x_rhs = df_m
        for a_i, b_i in uniq_pairs:
            x_rhs = (x_rhs * (c_d * a_i - b_i * m_hat)) % n

        y = run_alg_sqrt_standalone_c(n, f, m_root, pairs, b_alg_hint=4000)
        assert y is not None, f"Parallel Hensel sqrt failed at deg={deg}"
        assert (y * y) % n == (x_rhs * x_rhs) % n, f"Mismatch Y^2 != X^2 mod N for deg={deg}"

        ab = bench_alg_sqrt_ablation_c(n, f, m_root, pairs, b_alg_hint=4000)
        assert ab["ok"] and ab["hensel_peak_bits"] > 16384


def test_bin_smoothed_murphy_e_singularity_immunity_352b():
    n352, _, _ = generate_balanced_semiprime(352, random.Random(9600 + 352 * 10))
    for deg in (4, 5):
        poly = kleinjung_polyselect_c(n352, degree=deg)
        assert poly is not None, f"kleinjung_polyselect_c returned None at 352b deg={deg}"
        f = _make_primitive(poly["f"])
        g = _make_primitive(poly["g"])
        assert len(f) == deg + 1 and _is_irreducible_over_q_small(f)
        assert abs(exact_poly_resultant(g, f)) == n352

        b0_p, b1_p, a_lim_p, b_lim_p = _select_gnfs_params(352, f"kleinjung_1{deg}_sq")
        b0_f = float(max(500, b0_p))
        b1_f = float(max(700, b1_p))
        area_f = float(max(200000, 2 * a_lim_p * b_lim_p))
        q_avg_f = float(max(b1_p * 3.0, 20000.0))
        me_py = compute_murphy_e(
            g,
            f,
            skew=float(poly["skew"]),
            b0=b0_f,
            b1=b1_f,
            area=area_f,
            q_avg=q_avg_f,
            alpha_f=float(poly["alpha"]),
            n_samples=128,
        )
        assert abs(me_py - float(poly["murphy_e"])) / max(1e-30, me_py) < 1e-4

        # Verify no single quadrature node dominates E(F, g, s)
        lf_sc, sf = _scale_poly_for_eval(f)
        lg_sc, sg = _scale_poly_for_eval(g)
        r_ell = math.sqrt(area_f * q_avg_f)
        sx = math.sqrt(float(poly["skew"]))
        sy = 1.0 / sx
        c_bin = math.pi / (2.0 * math.e * 128.0)
        terms: list[float] = []
        for k in range(128):
            th = (k + 0.5) * math.pi / 128.0
            ct, st = math.cos(th), math.sin(th)
            x, y = r_ell * sx * ct, r_ell * sy * st
            dx, dy = -r_ell * sx * st, r_ell * sy * ct
            vf = sum(sf[i] * (x ** i) * (y ** (deg - i)) for i in range(deg + 1))
            dfx = sum(i * sf[i] * (x ** (i - 1)) * (y ** (deg - i)) for i in range(1, deg + 1))
            dfy = sum((deg - i) * sf[i] * (x ** i) * (y ** (deg - 1 - i)) for i in range(deg))
            vf_eff = math.hypot(vf, c_bin * (dfx * dx + dfy * dy))
            vg = sg[1] * x + sg[0] * y
            vg_eff = math.hypot(vg, c_bin * (sg[1] * dx + sg[0] * dy))
            ln_f = lf_sc + math.log(max(1e-300, vf_eff)) - math.log(q_avg_f) + float(poly["alpha"])
            ln_g = lg_sc + math.log(max(1e-300, vg_eff))
            terms.append(dickman_rho(max(1.0, ln_g / math.log(b0_f))) * dickman_rho(max(1.0, ln_f / math.log(b1_f))))
        max_share = max(terms) / sum(terms)
        assert max_share < 0.15, f"Quadrature node dominated 352b deg={deg}: max_share={max_share:.4f}"


def test_gpu_step1d_e2e_224b_parity():
    assert gnfs_gpu_available(), "CUDA/NVRTC GPU unavailable"
    n224, _, _ = generate_balanced_semiprime(224, random.Random(9600 + 224 * 10))
    poly = kleinjung_auto_evolved(n224)
    b0, b1, a_lim, b_lim = _select_gnfs_params(224, "kleinjung_auto_sq")
    parity = run_gpu_sieve_parity_c(n224, poly, b0, b1, a_lim, b_lim, n_sq_test=6)
    assert parity["invalid_gpu_hits"] == 0, f"Step 1D GPU invalid hit at 224b: {parity}"
    assert parity["cpu_surv"] > 0
    assert parity["overlap"] / parity["cpu_surv"] >= 0.99

    res = gnfs_factor(n224, mode="kleinjung_auto_sq", timeout_s=30.0, n_threads=0, use_mont_sqrt=False, use_gpu=True)
    assert res.solved, "Step 1D GPU kleinjung_auto_sq failed at 224b"
    assert verify_factorization(n224, res.factors)
    assert int(res.stats.get("n_rels", 0)) > 2048


def test_concurrent_2dep_abort_flag_sqrt_e2e():
    assert gnfs_gpu_available(), "CUDA/NVRTC GPU unavailable"
    n224, _, _ = generate_balanced_semiprime(224, random.Random(9491))
    res = gnfs_factor(n224, mode="kleinjung_auto_sq", timeout_s=45.0, n_threads=16, use_mont_sqrt=False, use_gpu=True)
    assert res.solved, "16-thread concurrent 2-dep abort_flag sqrt solve failed at 224b"
    assert verify_factorization(n224, res.factors)
    assert int(res.stats.get("n_rels", 0)) >= 2048
    assert int(res.stats.get("m_act", 0)) >= 2048


def test_v9_368b_deg5_auto_and_wide_jq_setup_parity():
    assert _select_gnfs_params(368, "kleinjung_auto_sq") == (620000, 980000, 2048, 1024)
    n368, _, _ = generate_balanced_semiprime(368, random.Random(9600 + 368 * 10))
    auto_p = kleinjung_auto_evolved(n368)
    assert auto_p["chosen_degree"] == 5
    f5 = _make_primitive(auto_p["f"])
    g5 = _make_primitive(auto_p["g"])
    assert len(f5) == 6 and len(g5) == 2
    assert _is_irreducible_over_q_small(f5)
    assert abs(exact_poly_resultant(g5, f5)) == n368

    assert gnfs_gpu_available(), "CUDA/NVRTC GPU unavailable"
    n128, _, _ = generate_balanced_semiprime(128, random.Random(9482))
    poly = kleinjung_auto_evolved(n128)
    b0, b1, _, _ = _select_gnfs_params(128, "kleinjung_auto_sq")
    for b_lim in (1024, 1280):
        parity = run_gpu_sieve_parity_c(n128, poly, b0, b1, 2048, b_lim, n_sq_test=4)
        assert parity["invalid_gpu_hits"] == 0, f"Wide J_q={b_lim} GPU parity hit invalid: {parity}"
        assert parity["cpu_surv"] > 0
        assert parity["overlap"] / parity["cpu_surv"] >= 0.99


def test_v10_kronecker_sqrt_and_384b_deg5_and_wide_t1_gpu_parity():
    assert _select_gnfs_params(368, "kleinjung_auto_sq") == (620000, 980000, 2048, 1024)
    assert _select_gnfs_params(384, "kleinjung_auto_sq") == (1150000, 1800000, 2048, 1024)

    n384, _, _ = generate_balanced_semiprime(384, random.Random(9600 + 384 * 10))
    auto_384 = kleinjung_auto_evolved(n384)
    assert auto_384["chosen_degree"] == 5
    f5 = _make_primitive(auto_384["f"])
    g5 = _make_primitive(auto_384["g"])
    assert len(f5) == 6 and f5[5] != 0 and len(g5) == 2
    assert _is_irreducible_over_q_small(f5)
    assert abs(exact_poly_resultant(g5, f5)) == n384
    assert math.isfinite(float(auto_384["murphy_e"])) and float(auto_384["murphy_e"]) > 0.0

    # Verify Kronecker-accelerated leaf path inside deg-5 256b Hensel sqrt with >=1200 pairs
    n256, _, _ = generate_balanced_semiprime(256, random.Random(9514))
    poly256 = kleinjung_deg5_evolved(n256)
    f256 = _make_primitive(poly256["f"])
    m_root = int(poly256["m"])
    deg = 5
    c_d = abs(f256[deg])
    f_sign = -1 if f256[deg] < 0 else 1
    f_hat = [0] * (deg + 1)
    f_hat[deg] = 1
    cd_pow = 1
    for j in range(deg - 1, -1, -1):
        f_hat[j] = (f_sign * f256[j]) * cd_pow
        cd_pow *= c_d
    m_hat = (c_d * m_root) % n256
    df_m = 0
    m_pow = 1
    for j in range(1, deg + 1):
        df_m = (df_m + j * f_hat[j] * m_pow) % n256
        m_pow = (m_pow * m_hat) % n256

    pairs: list[tuple[int, int]] = []
    uniq_pairs: list[tuple[int, int]] = []
    for k in range(1, 621):
        b = (k % 97) + 1
        a = ((k * 191 + 17) % 30000) - 15000
        while a == 0 or math.gcd(abs(a), b) != 1:
            a += 1
        uniq_pairs.append((a, b))
        pairs.extend([(a, b), (a, b)])
    assert len(pairs) >= 1200

    x_rhs = df_m
    for a_i, b_i in uniq_pairs:
        x_rhs = (x_rhs * (c_d * a_i - b_i * m_hat)) % n256

    y = run_alg_sqrt_standalone_c(n256, f256, m_root, pairs, b_alg_hint=4000)
    assert y is not None, "Deg-5 256b Kronecker Hensel sqrt failed"
    assert (y * y) % n256 == (x_rhs * x_rhs) % n256

    # Verify wide-T1 (gpu_split_p=16384 when B1>=200000, W<=8192) + 4-lane/32-lane filter parity on 256b
    assert gnfs_gpu_available(), "CUDA/NVRTC GPU unavailable"
    b0_256, b1_256, al_256, bl_256 = _select_gnfs_params(256, "kleinjung_auto_sq")
    assert b1_256 >= 200000 and 2 * al_256 <= 8192
    parity = run_gpu_sieve_parity_c(n256, poly256, b0_256, b1_256, al_256, bl_256, n_sq_test=4)
    assert parity["invalid_gpu_hits"] == 0, f"Wide-T1 256b GPU parity invalid hit: {parity}"
    assert parity["cpu_surv"] > 0
    assert parity["overlap"] / parity["cpu_surv"] >= 0.99


def test_v11_fast_td_and_400b_deg5_parity():
    assert _select_gnfs_params(368, "kleinjung_auto_sq") == (620000, 980000, 2048, 1024)
    assert _select_gnfs_params(384, "kleinjung_auto_sq") == (1150000, 1800000, 2048, 1024)
    assert _select_gnfs_params(400, "kleinjung_auto_sq") == (2000000, 3200000, 2048, 1024)

    n400, _, _ = generate_balanced_semiprime(400, random.Random(9600 + 400 * 10))
    auto_400 = kleinjung_auto_evolved(n400)
    assert auto_400["chosen_degree"] == 5
    f5 = _make_primitive(auto_400["f"])
    g5 = _make_primitive(auto_400["g"])
    assert len(f5) == 6 and f5[5] != 0 and len(g5) == 2
    assert _is_irreducible_over_q_small(f5)
    assert abs(exact_poly_resultant(g5, f5)) == n400
    assert math.isfinite(float(auto_400["murphy_e"])) and float(auto_400["murphy_e"]) > 0.0

    assert gnfs_gpu_available(), "CUDA/NVRTC GPU unavailable"
    n256, _, _ = generate_balanced_semiprime(256, random.Random(9514))
    poly256 = kleinjung_deg5_evolved(n256)
    b0_256, b1_256, al_256, bl_256 = _select_gnfs_params(256, "kleinjung_auto_sq")
    parity = run_gpu_sieve_parity_c(n256, poly256, b0_256, b1_256, al_256, bl_256, n_sq_test=4)
    assert parity["invalid_gpu_hits"] == 0, f"v11 256b GPU parity invalid hit: {parity}"
    assert parity["cpu_surv"] > 0
    assert parity["overlap"] / parity["cpu_surv"] >= 0.99

    n224, _, _ = generate_balanced_semiprime(224, random.Random(9600 + 224 * 10))
    res = gnfs_factor(n224, mode="kleinjung_auto_sq", timeout_s=30.0, n_threads=0, use_mont_sqrt=False, use_gpu=True)
    assert res.solved, "v11 GPU kleinjung_auto_sq failed at 224b"
    assert verify_factorization(n224, res.factors)
    assert int(res.stats.get("n_rels", 0)) > 2048


def test_v12_multislice_lanczos128_and_416b_parity():
    # Verify <=400b params remain untouched while >=416b params map cleanly to 2-slice buckets
    assert _select_gnfs_params(368, "kleinjung_auto_sq") == (620000, 980000, 2048, 1024)
    assert _select_gnfs_params(384, "kleinjung_auto_sq") == (1150000, 1800000, 2048, 1024)
    assert _select_gnfs_params(400, "kleinjung_auto_sq") == (2000000, 3200000, 2048, 1024)
    assert _select_gnfs_params(416, "kleinjung_auto_sq") == (2800000, 4400000, 2048, 1024)
    assert _select_gnfs_params(432, "kleinjung_auto_sq") == (3600000, 5600000, 4096, 1024)
    assert _select_gnfs_params(448, "kleinjung_auto_sq") == (4600000, 7200000, 4096, 2048)

    # Verify 416b deg-5 polyselect + 2-slice GPU sieve + u192/u384 filter parity
    assert gnfs_gpu_available(), "CUDA/NVRTC GPU unavailable"
    n416, _, _ = generate_balanced_semiprime(416, random.Random(9600 + 416 * 10))
    auto_416 = kleinjung_auto_evolved(n416)
    assert auto_416["chosen_degree"] == 5
    f5 = _make_primitive(auto_416["f"])
    g5 = _make_primitive(auto_416["g"])
    assert len(f5) == 6 and f5[5] != 0 and len(g5) == 2
    assert _is_irreducible_over_q_small(f5)
    assert abs(exact_poly_resultant(g5, f5)) == n416
    assert math.isfinite(float(auto_416["murphy_e"])) and float(auto_416["murphy_e"]) > 0.0

    b0_416, b1_416, al_416, bl_416 = _select_gnfs_params(416, "kleinjung_auto_sq")
    parity = run_gpu_sieve_parity_c(n416, auto_416, b0_416, b1_416, al_416, bl_416, n_sq_test=4)
    assert parity["invalid_gpu_hits"] == 0, f"v12 416b 2-slice parity invalid hit: {parity}"
    assert parity["cpu_surv"] > 0
    assert parity["overlap"] / parity["cpu_surv"] >= 0.99

    # Verify W=128 GPU Block Lanczos v2 exact kernel nullspace parity and zero VRAM leak
    la_res = run_gpu_lanczos_parity_c(4096, 4250, seed=12007)
    assert la_res["bad_rows"] == 0, la_res
    assert la_res["n_vecs"] >= 16, la_res
    assert float(la_res["vram_leak_kb"]) < 1.0, la_res
