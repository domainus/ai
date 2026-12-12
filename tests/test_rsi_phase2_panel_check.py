from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase2 import extract, panel_check as check, pressure, protocol


def test_pressure_halves_and_noisy_forecast_reconstructed_from_counts():
    rng = np.random.default_rng(87)
    native, rotated = rng.normal(size=(2, 12, 128, 3, 4))
    y = rng.integers(4, size=(12, 128), dtype=np.uint8)
    y[:3] = np.arange(3)[:, None]
    native[0, :, :, 0] = rotated[0, :, :, 0] = 200
    native[1, :, :, 0] = rotated[1, :, :, 0] = -200
    report, raw = pressure.conditions(native, rotated, rng.integers(3, size=y.shape), y)
    tables = {k: np.stack([raw[name+"_"+k] for name in extract.VIEWS])[None, None]
              for k in ("atoms", "admitted", "first_atoms", "first_admitted")}
    for k, path in (("guard_curve", ("curve",)), ("held", ("split", "held"))):
        rows = []
        for name in extract.VIEWS:
            x = report[name]
            for item in path:
                x = x[item]
            rows.append(x)
        tables[k] = np.array(rows)[None, None]
    for k in ("mean", "mae", "rms"):
        expected = np.array([[report[name]["split"][method][k] for method in ("joint", "independent")]
                             for name in extract.VIEWS])
        if k == "mean":
            tables["split"] = expected[None, None]
        else:
            np.testing.assert_allclose(check.check(tables, 0)[k], expected, atol=5e-14)
    wrong = raw["native50_atoms"][:, 1:].sum((0, 1))
    actual = check.errors(wrong)
    reference = report["native50"]["false_positive"]
    assert actual["triple"] == reference["triple"] and actual["pairs"] == reference["pairs"]
    assert actual["pearson"] == pytest.approx(reference["correlation"])
    assert check.errors(np.zeros(8, int))["pearson"] == [None]*3
    tables["held"][0, 0, 2, -1, 2] += 1e-5
    with pytest.raises(ValueError, match="held"):
        check.check(tables, 0)


def test_miss_recurrence_matches_all_raw_counts():
    for m in (64, 128):
        expected = [[1-comb(m-a, k)/comb(m, k) for k in protocol.SEARCH] for a in range(m+1)]
        np.testing.assert_allclose(check.chance(m), expected, atol=2e-15)
