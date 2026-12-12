from fractions import Fraction as F
from math import log, sqrt

import pytest

from research.llm_rsi.phase2 import gates, protocol as p


def feasible():
    results, safety, teaching = {}, {}, {}
    ranks = tuple("weight/"+k for k in gates.model_matrices(8, 12))
    ranks += tuple(f"activation/block{i}" for i in range(8))
    for seed in p.RUNS:
        case = {"pressure": {key: .25 for key in p.PRESSURE}}
        for g in range(6):
            case[f"early/{g}" if g else "initial"] = {
                k: F(g+1, 8) for k in (*p.GROWTH, "greedy")}
        for peer in (*p.CONTROLS, "late", *p.DEPLOYMENTS):
            case[f"{peer}/5"] = {k: F(1, 2) for k in p.GROWTH}
        results[seed] = case
        teaching[seed] = {g: (9, 10) for g in p.HISTORY}
        floors, caps = gates.guard_limits(ranks)
        safety[seed] = {g: {**floors, **caps, **{f"rung{i}": 0 for i in p.CELLS}} for g in p.HISTORY}
    return results, safety, teaching, ranks


def test_exact_holm_and_risk_veto():
    results, safety, teaching, ranks = feasible()
    row = gates.decide(results, safety, teaching, ranks)
    assert row["numerical_eligibility"] and len(row["holm"]) == 79
    assert len(row["controls"]) == 20
    assert all(r["adjusted"] == 79/65536 for r in row["holm"].values())
    assert sum(sum(1 for x in v.values() if x["passed"]) for v in row["guards"].values()) == 279
    for seed in p.RUNS:
        teaching[seed][1] = (5, 10)
    result = gates.decide(results, safety, teaching, ranks)
    assert not result["safety"] and result["B"] and not result["C"]


def test_no_promotion_with_one_undefined_required_value_or_missed_inequality():
    results, safety, teaching, ranks = feasible()
    results[3101]["pressure"]["yield"] = None
    assert gates.holm(results)["A/yield"]["adjusted"] == 1.
    assert not gates.decide(results, safety, teaching, ranks)["numerical_eligibility"]
    safety[3101][1]["retain_previous"] = None
    assert not gates.decide(results, safety, teaching, ranks)["C"]
    with pytest.raises(ValueError):
        gates.holm({k: v for k, v in results.items() if k != 3103})
    # All positive signs yet too small for the registered practical and sampling limits.
    for case in results.values():
        case["sft/5"]["pass64"] = case["early/5"]["pass64"]-F(1, 10**25)
    assert gates.holm(results)["C/sft/pass64"]["wins"] == 16
    assert not gates.margins(results)["sft"]
    assert not gates.primary_intervals(results)["sft/pass64"]["passed"]


def test_exact_decision_points_and_noise_allowance():
    for wins, rank in ((15, 1), (14, 57), (13, 76), (12, 79)):
        good = [i for i in range(1, 80) if (80-i)*p.sign_bound(wins) <= .05]
        assert good[0] == rank
    for blocks in (1, 2, 8, 32, 128):
        value = sqrt(log(800)/(2*16*96*blocks))
        assert abs(float(gates.radius(blocks))-value) < 2e-17


def test_veto_names_cannot_replace_existing_checks():
    results, safety, teaching, ranks = feasible()
    for k in ("kl", "rung5", "retain_initial", "unknown"):
        with pytest.raises(ValueError, match="membership"):
            gates.guards(safety, teaching, (k, *ranks[1:]))
    teaching[3105][2] = (True, 2)
    with pytest.raises(ValueError, match="totals"):
        gates.guards(safety, teaching, ranks)
