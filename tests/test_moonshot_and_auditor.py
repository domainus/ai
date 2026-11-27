"""Verification tests for Track A (Moonshot Probes & Evolved GNFS) and Track B (2048b RSA Auditor)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from research.factoring.boneh_durfee import boneh_durfee_factor, generate_small_d_rsa, wiener_attack
from research.factoring.classical_titans_lab import (
    eval_poly,
    exact_poly_resultant,
    gnfs_base_m_poly,
    sieve_poly_pair_smoothness,
)
from research.factoring.lll_bigint import lll_mpmath
from research.factoring.math_utils import generate_balanced_semiprime, is_probable_prime, random_prime, verify_factorization
from research.factoring.moonshot_nonsmooth_lab import (
    class_group_non_smooth_probe,
    ec_torsion_residue_probe,
    gnfs_root_sieve_evolved_poly,
    quadratic_norm_lattice_probe,
)
from research.factoring.rsa_auditor_2048 import (
    _generate_smooth_pm1_or_pp1_2048b,
    audit_rsa_key,
    batch_gcd_pool,
    cold_boot_key_recovery,
    coppersmith_high_bits_c99,
    corrupt_cold_boot_key,
    ecm_small_factor_attack,
    fermat_close_primes_attack,
    pollard_pm1_fast,
    williams_pp1_attack,
)


def test_class_group_non_smooth_probe_no_leak_and_pos_control() -> None:
    """Class group probe passes 24b positive control and finds zero leak on balanced semiprimes."""
    res = class_group_non_smooth_probe(bits_list=(48, 64), n_seeds=4, walk_steps=24, seed_base=9301)
    assert res["pos_control_24b_solved"] == res["pos_control_24b_trials"] == 5
    assert res["total_ambig_splits"] == 0
    assert res["leak_detected"] is False


def test_ec_torsion_probe_paired_no_leak_and_5torsion_control() -> None:
    """Paired semiprime-vs-prime EC probe passes 5-torsion CRT control with zero leak."""
    res = ec_torsion_residue_probe(bits_list=(48, 64), n_seeds=6, k_max=32, seed_base=9351)
    assert res["pos_control_5torsion_solved"] == res["pos_control_trials"] == 5
    assert res["clean_accidental_splits"] == 0
    assert res["leak_detected"] is False


def test_quadratic_norm_2048b_cornacchia_and_falsified_search() -> None:
    """Cornacchia splits 2048b keys with sqrt(-1) hint; zero-leak search scales super-polynomially."""
    res = quadratic_norm_lattice_probe(search_bits=(16, 20, 24, 28, 32, 36), n_seeds=11, seed_base=9401)
    assert res["pos_control_2048b_solved"] == res["pos_control_2048b_trials"] == 5
    assert all(r["found"] == r["n_seeds"] for r in res["zero_leak_ladder"])
    assert res["falsifier"]["verdict"].startswith("FALSIFIED_")


def test_evolved_gnfs_root_sieve_identity_and_beats_base_m() -> None:
    """2D root-sieve evolved GNFS selector preserves resultant identity and beats Base-m."""
    rng = random.Random(9101)
    n, _, _ = generate_balanced_semiprime(96, rng)
    pb = gnfs_base_m_poly(n, degree=3)
    pe = gnfs_root_sieve_evolved_poly(n, degree=3)

    assert eval_poly(pe["f"], pe["m"]) == n
    assert abs(exact_poly_resultant(pe["g"], pe["f"])) == n
    assert pe["score"] < pb["score"]
    assert pe["alpha"] < pb["alpha"]

    sb = sieve_poly_pair_smoothness(pb["g"], pb["f"], skew=1.0, area_target=25_000, b_smooth=6_000)
    se = sieve_poly_pair_smoothness(pe["g"], pe["f"], skew=min(64.0, pe["skew"]), area_target=25_000, b_smooth=6_000)
    assert se["joint_smooth_rate"] > 2.0 * sb["joint_smooth_rate"]


def test_batch_gcd_pool_finds_shared_primes_zero_false_positives() -> None:
    """Bernstein Batch-GCD recovers shared-prime keys with zero false positives."""
    rng = random.Random(9602)
    moduli: list[int] = []
    for _ in range(2):
        sp = random_prime(256, rng)
        c1 = random_prime(256, rng)
        c2 = random_prime(256, rng)
        while len({sp, c1, c2}) < 3:
            c2 = random_prime(256, rng)
        moduli.extend([sp * c1, sp * c2])
    for _ in range(12):
        n_clean, _, _ = generate_balanced_semiprime(512, rng)
        moduli.append(n_clean)

    gcds = batch_gcd_pool(moduli)
    for g, n_val in zip(gcds[:4], moduli[:4]):
        assert 1 < g < n_val and n_val % g == 0
    for g in gcds[4:]:
        assert g == 1


def test_fermat_pollard_pm1_williams_pp1_ecm_2048b() -> None:
    """Classical/ECM attacks split vulnerable 2048-bit RSA keys."""
    rng_f = random.Random(9601 + 200)
    while True:
        cand = rng_f.getrandbits(1024) | (3 << 1022) | 1
        if is_probable_prime(cand):
            p_f = cand
            break
    q_f = p_f + (rng_f.getrandbits(516) | 2)
    if (q_f & 1) == 0:
        q_f += 1
    while not is_probable_prime(q_f):
        q_f += 2
    n_f = p_f * q_f
    r_f = fermat_close_primes_attack(n_f)
    assert r_f["solved"] and verify_factorization(n_f, {r_f["factor"]: 1, n_f // r_f["factor"]: 1})

    n_pm1, _, _ = _generate_smooth_pm1_or_pp1_2048b(-1, 18_000, random.Random(9601 + 300))
    r_pm1 = pollard_pm1_fast(n_pm1, b1=25_000, timeout_s=3.0)
    assert r_pm1["solved"] and verify_factorization(n_pm1, {r_pm1["factor"]: 1, n_pm1 // r_pm1["factor"]: 1})

    n_pp1, _, _ = _generate_smooth_pm1_or_pp1_2048b(+1, 18_000, random.Random(9601 + 400))
    r_pp1 = williams_pp1_attack(n_pp1, b1=20_000, timeout_s=5.0)
    assert r_pp1["solved"] and verify_factorization(n_pp1, {r_pp1["factor"]: 1, n_pp1 // r_pp1["factor"]: 1})

    rng_e = random.Random(9601 + 500)
    while True:
        p_e = random_prime(32, rng_e)
        q_e = random_prime(2016, rng_e)
        n_e = p_e * q_e
        if n_e.bit_length() == 2048:
            break
    r_ecm = ecm_small_factor_attack(n_e, timeout_s=6.0)
    assert r_ecm["solved"] and verify_factorization(n_e, {r_ecm["factor"]: 1, n_e // r_ecm["factor"]: 1})


def test_wiener_and_boneh_durfee_2048b() -> None:
    """Wiener (delta=0.24) and Boneh-Durfee m=5 (delta=0.262) crack 2048-bit RSA keys."""
    w_info = generate_small_d_rsa(2048, 0.24, random.Random(10201))
    r_w = wiener_attack(int(w_info["n"]), int(w_info["e"]))
    assert r_w["solved"] and verify_factorization(int(w_info["n"]), {r_w["factor"]: 1, int(w_info["n"]) // r_w["factor"]: 1})

    bd_info = generate_small_d_rsa(2048, 0.262, random.Random(10301))
    r_bd = boneh_durfee_factor(
        int(bd_info["n"]), int(bd_info["e"]), delta_bound=0.265, m=5, use_hillclimb=True, use_native_resultant=True
    )
    assert r_bd["solved"] and verify_factorization(int(bd_info["n"]), {r_bd["factor"]: 1, int(bd_info["n"]) // r_bd["factor"]: 1})


def test_coppersmith_msb_and_lsb_2048b() -> None:
    """C99 Coppersmith breaks 2048-bit RSA when 58% MSB or LSB of p are leaked."""
    rng = random.Random(9601 + 800)
    n, p, _ = generate_balanced_semiprime(2048, rng)
    unk = 430

    p_msb = (p >> unk) << unk
    r_msb = coppersmith_high_bits_c99(n, p_msb, unk, mode="msb")
    assert r_msb["solved"] and r_msb["factor"] == p

    lsb_bits = p.bit_length() - unk
    p_lsb = p & ((1 << lsb_bits) - 1)
    r_lsb = coppersmith_high_bits_c99(n, p_lsb, unk, mode="lsb")
    assert r_lsb["solved"] and r_lsb["factor"] == p


def test_cold_boot_2048b_recovery_20_and_30_pct() -> None:
    """Heninger-Shacham beam search recovers 2048-bit RSA keys from 20% and 30% DRAM decay."""
    for dec in (0.20, 0.30):
        rng = random.Random(9700 + round(dec * 100))
        while True:
            n, p, q = generate_balanced_semiprime(2048, rng)
            phi = (p - 1) * (q - 1)
            if math.gcd(65537, phi) == 1:
                break
        d = pow(65537, -1, phi)
        dp = d % (p - 1)
        dq = d % (q - 1)
        noisy = corrupt_cold_boot_key(p, q, d, dp, dq, dec, rng)
        res = cold_boot_key_recovery(
            n, 65537, noisy["p_noisy"], noisy["q_noisy"], noisy["d_noisy"], noisy["dp_noisy"], noisy["dq_noisy"], decay_rate=dec
        )
        assert res["solved"] and verify_factorization(n, {res["factor"]: 1, n // res["factor"]: 1})


def test_clean_2048b_rsa_control_stays_secure() -> None:
    """Clean healthy 2048-bit balanced RSA key with e=65537 resists all auditor stages."""
    rng = random.Random(9991)
    n, _, _ = generate_balanced_semiprime(2048, rng)
    res = audit_rsa_key(n, e=65537, hints=None, timeout_s=2.0)
    assert res["cracked"] is False
    assert res["factors"] is None


def test_lll_mpmath_iteration_cap_no_hang() -> None:
    """Bounded size-reduction and swap limits prevent precision oscillation hangs in lll_mpmath."""
    rng = random.Random(4242)
    big = 1 << 512
    basis = [[big * rng.randint(1, 50) + rng.randint(0, 1 << 256) for _ in range(8)] for _ in range(8)]
    red = lll_mpmath(basis, prec=128, max_size_red_passes=4, max_swaps=20)
    assert len(red) == 8 and all(len(row) == 8 for row in red)


def test_moonshot_and_auditor_json_and_report_integrity() -> None:
    """Verify full campaign JSON & HTML report integrity, 11/11 CRACKED, 1/1 SECURE, zero errors."""
    root = Path(__file__).resolve().parents[1]
    json_path = root / "results" / "factoring_moonshot_and_auditor.json"
    html_path = root / "reports" / "factoring_moonshot_auditor_report.html"
    assert json_path.exists() and html_path.exists()

    data = json.loads(json_path.read_text())
    ta = data["track_a_moonshot"]
    assert ta["class_group_probe"]["pos_control_24b_solved"] == 5
    assert ta["class_group_probe"]["total_ambig_splits"] == 0
    assert ta["class_group_probe"]["leak_detected"] is False

    assert ta["ec_torsion_probe"]["pos_control_5torsion_solved"] == 5
    assert ta["ec_torsion_probe"]["clean_accidental_splits"] == 0
    assert ta["ec_torsion_probe"]["leak_detected"] is False

    assert ta["quadratic_norm_probe"]["pos_control_2048b_solved"] == 5
    assert ta["quadratic_norm_probe"]["falsifier"]["verdict"].startswith("FALSIFIED_")

    eg = ta["evolved_gnfs"]
    bm_rows = {r["bits"]: r for r in eg["methods"]["base_m_1_3"]}
    kl_rows = {r["bits"]: r for r in eg["methods"]["kleinjung_rot_1_3"]}
    rs_rows = {r["bits"]: r for r in eg["methods"]["root_sieve_evolved_1_3"]}
    for b in (96, 112, 128):
        assert rs_rows[b]["med_joint_smooth_cnt"] > bm_rows[b]["med_joint_smooth_cnt"]
        assert rs_rows[b]["med_joint_smooth_cnt"] >= kl_rows[b]["med_joint_smooth_cnt"]
    assert eg["probe_256b"]["root_sieve_evolved_1_3"]["med_score"] < eg["probe_256b"]["kleinjung_rot_1_3"]["med_score"]
    for mkey, fal in eg["falsifiers"].items():
        assert fal["verdict"].startswith("FALSIFIED_"), mkey

    scenarios = data["track_b_auditor_2048"]["scenarios"]
    assert len(scenarios) == 12
    for sc in scenarios:
        if sc["key"] == "clean_2048b":
            assert sc["cracked"] == 0
            assert sc["status"] == "SECURE"
        else:
            assert sc["cracked"] == sc["trials"], sc
            assert sc["status"] == "CRACKED", sc
            if sc["key"] == "batch_gcd_128":
                assert sc["false_positives"] == 0

    html = html_path.read_text()
    assert "--card" in html
    assert "vh" not in html.lower() and "height:100%" not in html.lower()
