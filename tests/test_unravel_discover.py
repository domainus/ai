"""Unit and held-out live factoring tests for Automated Unravelling & Symbolic Congruence Discovery."""

from __future__ import annotations

from research.factoring.math_utils import verify_factorization
from research.factoring.mv_frontiers import (
    common_prime_mixed_gm_lp_bound,
    common_prime_wiener_factor,
    generate_common_prime_rsa,
    generate_multipower_rsa,
    multipower_wiener_factor,
)
from research.factoring.congruence_discover import discover_all_frontiers
from research.factoring.unravel_solvers import (
    common_prime_homog_eg_asymptotic,
    common_prime_homog_eg_factor,
    common_prime_homog_eg_lp_bound,
    crt_rsa_3level_filtration_lp_bound,
    crt_rsa_bm_linear_bound,
    crt_rsa_g2_pure_modular_bound,
    crt_rsa_jm07_bound,
    generate_crt_rsa_full_e,
    generate_small_prime_diff_rsa,
    multipower_mixed_ep_asymptotic_r2,
    multipower_mixed_ep_factor,
    multipower_mixed_ep_lp_bound,
    spd_de_weger_wiener_factor,
    spd_fermat_baseline,
    spd_unravelled_asymptotic,
    spd_unravelled_factor,
    spd_unravelled_lp_bound,
    standard_rsa_unravelling_audit,
)


def test_symbolic_discovery_all_five_families() -> None:
    families = discover_all_frontiers()
    by_name = {f["family"]: f for f in families}
    assert set(by_name) == {
        "standard_rsa",
        "multipower_rsa",
        "common_prime_rsa",
        "crt_rsa",
        "small_prime_diff_rsa",
    }
    for fam in families:
        assert fam["all_congruences_verified"] is True

    mp = by_name["multipower_rsa"]
    assert any(fac["factor"] == "p" and fac["exponent"] >= 2 for fac in mp["public_factors_discovered"])

    cp = by_name["common_prime_rsa"]
    assert any(fac["factor"] == "G" and fac["carrier"] == "N - 1" for fac in cp["public_factors_discovered"])
    assert any(c["name"] == "dual_mod_eG" and c["verified_on_live_key"] for c in cp["congruences_harvested"])

    crt = by_name["crt_rsa"]
    crt_names = {c["name"] for c in crt["congruences_harvested"]}
    assert {"tlp_level1_mod_e", "tlp_level2_mod_e2", "tlp_5monom_over_Z"}.issubset(crt_names)


def test_multipower_mixed_ep_orientation_phase_transition() -> None:
    lp_k_62 = multipower_mixed_ep_lp_bound(r=2, te=6, tp=2, orientation="k_leading")
    lp_u_62 = multipower_mixed_ep_lp_bound(r=2, te=6, tp=2, orientation="u_leading")
    assert lp_k_62["delta_max"] - lp_u_62["delta_max"] > 0.12

    lp_k_84 = multipower_mixed_ep_lp_bound(r=2, te=8, tp=4, orientation="k_leading")
    lp_u_84 = multipower_mixed_ep_lp_bound(r=2, te=8, tp=4, orientation="u_leading")
    assert lp_k_84["delta_max"] - lp_u_84["delta_max"] > 0.12

    lp_k_94 = multipower_mixed_ep_lp_bound(r=2, te=9, tp=4, orientation="k_leading")
    assert lp_k_94["delta_max"] > 2.0 / 9.0 + 0.005

    lp_k_208 = multipower_mixed_ep_lp_bound(r=2, te=20, tp=8, orientation="k_leading")
    assert lp_k_208["delta_max"] > 0.245

    asym = multipower_mixed_ep_asymptotic_r2()
    assert 0.2628 < asym < 0.2630


def test_multipower_mixed_ep_live_512bit() -> None:
    inst = generate_multipower_rsa(bits=512, r=2, delta=0.215, seed=6001)
    n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
    res = multipower_mixed_ep_factor(n, e, delta_target=0.215, r=2, te=6, tp=2)
    assert res["solved"] is True
    assert res["factors"] == {p: 2, q: 1}
    assert verify_factorization(n, res["factors"])


def test_multipower_mixed_ep_live_above_may_ceiling() -> None:
    inst = generate_multipower_rsa(bits=256, r=2, delta=0.223, seed=6001)
    n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
    assert inst["delta_actual"] > 2.0 / 9.0

    wiener = multipower_wiener_factor(n, e, r=2)
    res = multipower_mixed_ep_factor(n, e, delta_target=0.223, r=2, te=9, tp=4, prec_bits=768)
    assert wiener["solved"] is False
    assert res["solved"] is True
    assert res["factors"] == {p: 2, q: 1}
    assert verify_factorization(n, res["factors"])


def test_common_prime_homog_eg_closed_form_and_lp() -> None:
    for g in (0.10, 0.15, 0.20, 0.25, 0.30):
        wiener = max(0.0, 0.25 - 0.5 * g)
        asym = common_prime_homog_eg_asymptotic(g)
        assert abs(asym - (0.25 - 0.5 * g + 0.5 * g * g)) < 1e-12
        assert asym > wiener
        lp = common_prime_homog_eg_lp_bound(g, te=16, tg=max(2, round(16 * g)))
        if g >= 0.15:
            assert lp["delta_max"] > wiener


def test_common_prime_homog_eg_live_512bit() -> None:
    for gamma, delta, te, tg in ((0.15, 0.178, 12, 2), (0.25, 0.140, 8, 2)):
        inst = generate_common_prime_rsa(bits=512, gamma=gamma, delta=delta, seed=6001)
        n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
        wiener = common_prime_wiener_factor(n, e)
        res = common_prime_homog_eg_factor(n, e, gamma=gamma, delta_target=delta, te=te, tg=tg)
        assert wiener["solved"] is False
        assert res["solved"] is True
        assert res["factors"] == {p: 1, q: 1}
        assert verify_factorization(n, res["factors"])


def test_common_prime_full_spectrum_closure() -> None:
    for g in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        best_gm = max(
            common_prime_mixed_gm_lp_bound(g, tg, tm)["delta_max"]
            for tg in (3, 6, 9, 12, 15)
            for tm in (3, 6, 9, 12, 15)
        )
        unified = max(common_prime_homog_eg_asymptotic(g), best_gm)
        classical = max(max(0.0, 0.25 - 0.5 * g), g * g)
        assert unified > classical + 1e-4


def test_crt_rsa_full_e_generator_and_identities() -> None:
    inst = generate_crt_rsa_full_e(bits=512, delta=0.07, seed=6001)
    n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
    dp, dq, k, l = inst["dp"], inst["dq"], inst["k"], inst["l"]
    assert inst["alpha_actual"] > 0.98
    assert (e * dp) % (p - 1) == 1
    assert (e * dq) % (q - 1) == 1
    s = p + q - 1
    z = k * l
    x = dp * dq
    y = dp + dq
    g1 = 1 - n * z + z * s
    g2 = -e * y + g1
    f_tlp = e * e * x + g2
    assert f_tlp == 0
    assert g1 % e == 0
    assert g2 % (e * e) == 0


def test_crt_rsa_3level_filtration_and_pure_modular_g2() -> None:
    assert crt_rsa_bm_linear_bound(1.0) == 0.0
    jm50 = crt_rsa_jm07_bound(50, 15, alpha=1.0)
    assert jm50["delta_max"] > 0.064
    g2_pure = crt_rsa_g2_pure_modular_bound(40, 80, alpha=1.0)
    assert g2_pure["delta_max"] > 0.025

    tr0_on = crt_rsa_3level_filtration_lp_bound(6, 0, 3, 6, alpha=1.0, use_g12=True)
    tr0_off = crt_rsa_3level_filtration_lp_bound(6, 0, 3, 6, alpha=1.0, use_g12=False)
    assert tr0_on["delta_max"] > 0.007
    assert tr0_off["delta_max"] == 0.0

    tr3_on = crt_rsa_3level_filtration_lp_bound(6, 3, 3, 6, alpha=1.0, use_g12=True)
    jm3 = crt_rsa_jm07_bound(3, 3, alpha=1.0)
    assert tr3_on["delta_max"] > jm3["delta_max"]


def test_spd_unravelled_lp_and_live_512bit() -> None:
    lp = spd_unravelled_lp_bound(0.40, m=6)
    assert lp["delta_max"] > 0.40 > lp["de_weger_wiener"]
    assert abs(lp["de_weger_wiener"] - 0.35) < 1e-12
    assert spd_unravelled_asymptotic(0.40) > 0.45

    inst = generate_small_prime_diff_rsa(bits=512, gamma=0.40, delta=0.40, seed=6001)
    n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
    fermat = spd_fermat_baseline(n)
    dw_wiener = spd_de_weger_wiener_factor(n, e)
    res = spd_unravelled_factor(n, e, gamma=0.40, delta_target=0.40, m=4)
    assert fermat["solved"] is False
    assert dw_wiener["solved"] is False
    assert res["solved"] is True
    assert res["factors"] == {p: 1, q: 1}
    assert verify_factorization(n, res["factors"])


def test_standard_rsa_unravelling_barrier_audit() -> None:
    audit = standard_rsa_unravelling_audit(m=6)
    by_m = {r["method"]: r["delta_max"] for r in audit["methods"]}
    assert by_m["Unravelled HM u-leading"] > by_m["Non-unravelled f(k,s) mod e"] > by_m["Wiener linear (m=1)"]
    assert by_m["Unravelled k-leading (mod e)"] <= 0.2501
    assert by_m["Integer poly ed-1=k*phi over Z"] <= 0.2501


def test_c_lll_high_spread_stability() -> None:
    inst = generate_multipower_rsa(bits=384, r=2, delta=0.215, seed=6002)
    n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
    res = multipower_mixed_ep_factor(n, e, delta_target=0.215, r=2, te=6, tp=2)
    assert res["solved"] is True
    assert res["lll_ms"] > 0.0
    assert res["factors"] == {p: 2, q: 1}
    assert verify_factorization(n, res["factors"])
