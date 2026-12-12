"""Post-retirement diagnostics on synthetic laws and the released aggregate records."""

from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import pytest

from research.llm_rsi.diagnostics import frontier, resolution
from research.llm_rsi.diagnostics.retries import compare
from research.llm_rsi.records import HERE, load, sha


def test_zero_risk_and_gate_denominator():
    x = np.array([1/4, 1/8])
    assert resolution.zero_risk(x, 3) == pytest.approx((3/4*7/8)**3)
    assert resolution.zero_risk(np.array([1e-20]), 10**20) == pytest.approx(np.exp(-1))
    for bad in (np.array([]), np.array([-1e-6]), np.array([np.nan]), np.array([[.2]])):
        with pytest.raises(ValueError):
            resolution.zero_risk(bad, 128)


def test_exact_retry_crossover_with_common_policies():
    left, right = np.array([.875, .0625]), np.array([.25, .25])
    row = compare(left, right)
    assert row["quantile_sign_runs"] == [(-1, 1), (1, 1)]
    lo, hi = row["crossing"]
    assert lo["sign"] == 1 and hi["sign"] == -1 and hi["k"] == lo["k"]+1
    for bound in (lo, hi):
        k, scale = bound["k"], int(bound["denominator"])
        exact = Q(3, 4)**k-(Q(1, 8)**k+Q(15, 16)**k)/2
        assert int(bound["lower"]) <= exact*scale <= int(bound["upper"])


def test_retired_records_and_chart_use_matched_evidence():
    folder = Path(resolution.__file__).parent
    panel = load(folder/"panels4to12.json")
    for name, r in panel.items():
        assert r["summary_sha256"] == sha(HERE/name/"results"/"summary.json")
        assert r["votes"] == r["panels"]*195 and r["perfect_max_error"] < 1e-13
    item = load(folder/"resolution12.json")
    assert item["warm"]["summary_sha256"] == item["retry"]["summary_sha256"] == panel["signed"]["summary_sha256"]
    data = frontier.render()
    assert "/*EVIDENCE*/" not in data and "Winner only" in data and "H first" in data
