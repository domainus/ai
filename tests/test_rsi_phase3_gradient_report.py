"""Review the published mechanism screen without refitting the rules."""
from math import comb
import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import gradient_tape as gt, gradient_rule as rule, gradient_trial as trial
from research.llm_rsi.phase3.domain import HERE
from research.llm_rsi.phase3.pilot import digest


def test_population_stops_after_one_step():
    # All 256 independent words, each repeated four times.
    f = np.array([1. if (z % 256).bit_count() <= 4 else -1. for z in range(1024)])
    spectrum = gt.transform(f)/1024
    assert (abs(spectrum) == 70/256).sum() == 10
    result = rule.project(f.mean()*spectrum, 9)
    assert result@f/1024 == pytest.approx(.99436604476782)
    assert np.allclose(rule.project((result@f/1024)*spectrum, 9), result)


def test_recorded_update_scores():
    locks, report = [json.loads((HERE/f"gradient-{part}-7601.json").read_bytes())
                     for part in ("rules", "hits")]
    assert report["lock"] == digest(locks)
    assert len(locks["panels"]) == len(report["calibration"]) == 48
    for r in locks["panels"]:
        for mode, v in r["history"].items():
            assert len(v["blind"]) == len(v["hashes"]) == 7
            assert v["pick"] == np.argmax(v["blind"])
            name = "best" if mode == "self" else mode
            assert r["commit"][name] == v["hashes"][v["pick"]]
            assert r["commit"]["G1"] == v["hashes"][1]
        assert r["history"]["self"]["hashes"] == [r["commit"][f"G{i}"] for i in range(7)]
    scores = report["summary"]
    for k, v in scores.items():
        c = np.array(v["counts"])
        assert c.shape == (96, 6)
        assert c.sum() == v["work"][0] and v["work"][1] <= c.size*16*(112 if k=="extra" else 56)
        for m in (1, 4, 16):
            ans = v["passes"][str(m)]
            totals = [sum(comb(16, m)-comb(16-i, m) for i in row) for row in c.T]
            assert ans["rung"] == [n/(96*comb(16, m)) for n in totals]
            assert ans["mean"] == pytest.approx(sum(totals)/(c.size*comb(16, m)))
            assert ans["d"] == max((p for p, n in zip(trial.RUNGS, totals, strict=True)
                                     if 2*n >= 96*comb(16, m)), default=0)
        if "alignment" in v:
            rows = [r[k] for r in report["calibration"]]
            mu = np.array([1.62/np.pi*x["c"]**2 for x in rows])
            variance = (2*(12-mu**2)+88*(mu-mu**2))/(40*24*23)
            residual = (np.array([x["realized"] for x in rows])-mu).sum()/variance.sum()**.5
            assert v["residual"] == pytest.approx(residual)
            assert v["alignment"] == pytest.approx(np.mean([x["c"] for x in rows]))
    assert trial.screen(scores) == report["screen"] and all(report["screen"].values())
    assert [scores[f"G{i}"]["work"][0] for i in range(7)] == [4513,4877,5420,5780,5840,6081,6219]
    assert scores["G6"]["passes"]["1"]["d"] > scores["G2"]["passes"]["1"]["d"]
