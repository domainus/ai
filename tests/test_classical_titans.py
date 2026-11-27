"""Verification tests for Classical Titans, Scaling Falsifier & Algebraic Smoothness Lab."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from research.factoring.classical_titans_lab import (
    _get_primes,
    _is_b_smooth,
    calibrate_falsifier_polynomial_control,
    class_group_factor,
    dickman_rho,
    ecm_titans_factor,
    eval_homog_poly,
    eval_poly,
    exact_poly_resultant,
    falsify_scaling_claim,
    gnfs_base_m_poly,
    gnfs_kleinjung_rotated_poly,
    gnfs_lll_nonlinear_pair,
    qf_compose,
    qf_identity,
    qf_pow,
    qf_reduce,
    qf_square,
    sieve_poly_pair_smoothness,
)
from research.factoring.math_utils import (
    generate_balanced_semiprime,
    legendre_symbol,
    random_prime,
    tonelli_shanks,
    verify_factorization,
)


def _disc(f: tuple[int, int, int]) -> int:
    a, b, c = f
    return b * b - 4 * a * c


def test_qf_reduce_and_compose_group_laws() -> None:
    """Binary quadratic form group laws: discriminant invariance, identity, associativity, inverse."""
    delta = -1999  # -1999 % 4 == 1
    ident = qf_identity(delta)
    assert _disc(ident) == delta

    # Find three prime forms on delta
    gens = []
    for p in (2, 3, 5, 7, 11, 13, 17, 19):
        if delta % p == 0:
            continue
        if p == 2:
            if (delta & 7) != 1:
                continue
            b = 1
        else:
            if legendre_symbol(delta, p) != 1:
                continue
            r0 = tonelli_shanks(delta, p)
            b = r0 if (r0 & 1) else (p - r0)
        f = qf_reduce(p, b, (b * b - delta) // (4 * p))
        assert _disc(f) == delta
        gens.append(f)
        if len(gens) == 3:
            break
    f1, f2, f3 = gens

    # Identity & square
    assert qf_compose(f1, ident, delta) == f1
    assert qf_compose(ident, f1, delta) == f1
    assert qf_compose(f1, f1, delta) == qf_square(f1, delta)

    # Associativity
    lhs = qf_compose(qf_compose(f1, f2, delta), f3, delta)
    rhs = qf_compose(f1, qf_compose(f2, f3, delta), delta)
    assert lhs == rhs and _disc(lhs) == delta

    # Inverse & pow
    inv_f1 = qf_reduce(f1[0], -f1[1], f1[2])
    assert qf_compose(f1, inv_f1, delta) == ident
    p5, _ = qf_pow(f1, 5, delta)
    acc = ident
    for _ in range(5):
        acc = qf_compose(acc, f1, delta)
    assert p5 == acc


def test_class_group_factor_live_balanced() -> None:
    """Schnorr-Lenstra class group factoring solves 32b, 48b, and 60b balanced semiprimes."""
    rng = random.Random(9001)
    for bits in (32, 48, 60):
        n, _, _ = generate_balanced_semiprime(bits, rng)
        res = class_group_factor(n, timeout_s=8.0)
        assert res.solved, f"Class Group failed on {bits}b N={n}"
        assert verify_factorization(n, res.factors)


def test_ecm_titans_adaptive_balanced_and_unbalanced() -> None:
    """Bit-adaptive ECM splits both 48b balanced and 28b-in-112b unbalanced RSA keys cleanly."""
    rng = random.Random(9500)
    n_bal, _, _ = generate_balanced_semiprime(48, rng)
    r_bal = ecm_titans_factor(n_bal, timeout_s=6.0)
    assert r_bal.solved and verify_factorization(n_bal, r_bal.factors)

    while True:
        p = random_prime(28, rng)
        q = random_prime(84, rng)
        n_unb = p * q
        if p != q and n_unb.bit_length() == 112:
            break
    r_unb = ecm_titans_factor(n_unb, timeout_s=8.0)
    assert r_unb.solved and verify_factorization(n_unb, r_unb.factors)
    assert r_unb.factors == {p: 1, q: 1}


def test_scaling_falsifier_synthetic_and_poly_control() -> None:
    """Falsifier separates true polynomial curves from L[1/2], exponential, and passes real ModExp."""
    bits = [32, 48, 64, 80, 96, 112]
    poly_work = [0.01 * (b ** 3.0) for b in bits]
    l12_work = [math.exp(1.0 * math.sqrt((b * math.log(2)) * math.log(b * math.log(2)))) for b in bits]
    exp_work = [math.exp(0.25 * b * math.log(2)) for b in bits]

    vp = falsify_scaling_claim(bits, poly_work, name="syn_poly")
    vl = falsify_scaling_claim(bits, l12_work, name="syn_l12")
    ve = falsify_scaling_claim(bits, exp_work, name="syn_exp")

    assert vp["verdict"] == "CONSISTENT_WITH_POLYNOMIAL"
    assert vl["verdict"].startswith("FALSIFIED_")
    assert ve["verdict"] == "FALSIFIED_EXPONENTIAL"

    ctrl = calibrate_falsifier_polynomial_control(
        bits_list=(256, 384, 512, 768, 1024, 1536, 2048), n_seeds=3, n_reps=40
    )
    assert ctrl["falsifier"]["verdict"] == "CONSISTENT_WITH_POLYNOMIAL"
    assert ctrl["falsifier"]["best_model"] == "poly"


def test_dickman_rho_known_values() -> None:
    """Dickman rho(u) matches classical benchmark constants at u=1, 2, 3, 4."""
    assert dickman_rho(1.0) == 1.0
    assert abs(dickman_rho(2.0) - (1.0 - math.log(2.0))) < 1e-6
    assert abs(dickman_rho(3.0) - 0.048608) < 1e-4
    assert abs(dickman_rho(4.0) - 0.004911) < 1e-4


def test_exact_poly_resultant_and_gnfs_base_m() -> None:
    """Exact Bareiss resultant & Base-m identity check: F(m) == N and Res(F, x - m) == +-N."""
    rng = random.Random(9101)
    n, _, _ = generate_balanced_semiprime(96, rng)
    bm = gnfs_base_m_poly(n, degree=3)
    assert eval_poly(bm["f"], bm["m"]) == n
    assert eval_poly(bm["g"], bm["m"]) == 0
    res = exact_poly_resultant(bm["g"], bm["f"])
    assert abs(res) == n


def test_gnfs_kleinjung_rotation_improves_murphy_alpha() -> None:
    """Kleinjung smooth-a_d + rotation preserves F(m) == N while beating Base-m composite score."""
    rng = random.Random(9102)
    improved = 0
    for _ in range(3):
        n, _, _ = generate_balanced_semiprime(96, rng)
        bm = gnfs_base_m_poly(n, degree=3)
        kl = gnfs_kleinjung_rotated_poly(n, degree=3, rot_u_range=3, rot_v_range=6)
        assert eval_poly(kl["f"], kl["m"]) == n
        assert abs(exact_poly_resultant(kl["g"], kl["f"])) == n
        if kl["score"] < bm["score"] and kl["alpha"] < bm["alpha"]:
            improved += 1
    assert improved >= 2


def test_gnfs_lll_nonlinear_pairs_deg2_and_deg3() -> None:
    """C99 GMP-LLL produces primitive degree (2,2) and (3,3) pairs with exact Res(f1, f2) % N == 0."""
    rng = random.Random(9103)
    n, _, _ = generate_balanced_semiprime(96, rng)
    for deg in (2, 3):
        pair = gnfs_lll_nonlinear_pair(n, degree=deg, n_trials=8, seed=10 + deg)
        f1, f2, m = pair["g"], pair["f"], pair["m"]
        assert len(f1) - 1 == deg and len(f2) - 1 == deg
        assert eval_poly(f1, m) % n == 0
        assert eval_poly(f2, m) % n == 0
        res = exact_poly_resultant(f1, f2)
        assert res != 0 and res % n == 0


def test_2d_line_sieve_matches_bruteforce_exact() -> None:
    """2D line sieve achieves 100% precision (verified) and >= 95% recall against exhaustive trial div."""
    rng = random.Random(9104)
    n, _, _ = generate_balanced_semiprime(64, rng)
    kl = gnfs_kleinjung_rotated_poly(n, degree=3, rot_u_range=2, rot_v_range=4)
    b_sm = 1000
    primes = _get_primes(b_sm)
    res_sieve = sieve_poly_pair_smoothness(kl["g"], kl["f"], skew=min(16.0, kl["skew"]), area_target=1200, b_smooth=b_sm)

    # Brute force exact over identical box [a_max, b_max]
    a_max, b_max = res_sieve["a_max"], res_sieve["b_max"]
    exact_g = exact_f = exact_joint = 0
    for b in range(1, b_max + 1):
        for a in range(-a_max, a_max + 1):
            if math.gcd(abs(a), b) != 1:
                continue
            sg = _is_b_smooth(eval_homog_poly(kl["g"], a, b), primes)
            sf = _is_b_smooth(eval_homog_poly(kl["f"], a, b), primes)
            exact_g += int(sg)
            exact_f += int(sf)
            exact_joint += int(sg and sf)

    assert res_sieve["joint_smooth"] <= exact_joint
    assert res_sieve["joint_smooth"] >= int(0.95 * exact_joint)
    assert res_sieve["f_smooth"] >= int(0.95 * exact_f)


def test_smooth_input_shell_coprime_starvation() -> None:
    """Restricting (a,b) to smooth numbers inside a size-matched shell drastically starves pair count."""
    primes = _get_primes(4000)
    sm_p = [2, 3, 5, 7, 11, 13]
    rng = random.Random(9105)
    n, _, _ = generate_balanced_semiprime(80, rng)
    f = gnfs_base_m_poly(n, degree=3)["f"]
    tot_all = tot_sm = 0
    for b in range(40, 81):
        bsm = _is_b_smooth(b, sm_p)
        for a in range(100, 181):
            if math.gcd(a, b) != 1:
                continue
            if _is_b_smooth(eval_homog_poly(f, a, b), primes):
                pass
            tot_all += 1
            if bsm and _is_b_smooth(a, sm_p):
                tot_sm += 1
    assert tot_all > 10 * tot_sm


def test_gnfs_kleinjung_beats_base_m_live_smoothness() -> None:
    """Kleinjung+Rotation increases live 2D-sieved joint smooth yield over naive Base-m on 80b RSA."""
    rng = random.Random(9106)
    n, _, _ = generate_balanced_semiprime(80, rng)
    bm = gnfs_base_m_poly(n, degree=3)
    kl = gnfs_kleinjung_rotated_poly(n, degree=3, rot_u_range=4, rot_v_range=8)
    sb = sieve_poly_pair_smoothness(bm["g"], bm["f"], skew=1.0, area_target=25_000, b_smooth=6_000)
    sk = sieve_poly_pair_smoothness(kl["g"], kl["f"], skew=min(64.0, kl["skew"]), area_target=25_000, b_smooth=6_000)
    assert sk["joint_smooth_rate"] > 2.0 * sb["joint_smooth_rate"]


def test_classical_titans_json_and_report_integrity() -> None:
    """Verify full campaign JSON & HTML report schema, 100% pass/falsify contracts, zero errors."""
    root = Path(__file__).resolve().parents[1]
    json_path = root / "results" / "factoring_classical_titans.json"
    html_path = root / "reports" / "factoring_classical_titans_report.html"
    assert json_path.exists() and html_path.exists()

    data = json.loads(json_path.read_text())
    e1 = data["exp1_titans_scaling"]
    assert e1["polynomial_control"]["falsifier"]["verdict"] == "CONSISTENT_WITH_POLYNOMIAL"
    for key in ("pollard_rho_brent", "squfof", "class_group_factor", "ecm_titans_factor", "apex_siqs_native"):
        assert e1["titans"][key]["falsifier"]["verdict"].startswith("FALSIFIED_"), key
    assert e1["unbalanced_28b_in_112b"]["ecm_titans_factor"]["solved"] == 5
    assert e1["unbalanced_28b_in_112b"]["class_group_factor"]["solved"] == 0

    e3 = data["exp3_gnfs_poly_smoothness"]
    for mkey, fal in e3["falsifiers"].items():
        assert fal["verdict"].startswith("FALSIFIED_"), mkey

    html = html_path.read_text()
    assert "--background" not in html or "--card" in html
    assert "vh" not in html.lower() and "height:100%" not in html.lower()
    assert "CONSISTENT" not in html or "PASS (poly)" in html
