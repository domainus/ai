"""The complete test roster can run using only a synthetic exam and training summaries."""

from hashlib import sha256

import numpy as np
import pytest

from research.llm_rsi.exam import opening
from research.llm_rsi.metrics import numerators
from research.llm_rsi.policy import BUDGET
from research.llm_rsi.records import digest, encode, write
from research.llm_rsi.exploration import comparison, exam, report, task
from research.llm_rsi.exploration.design import ARMS, K, SEARCH, SEEDS


def test_fixture_ladder_order_and_independent_permutation(tmp_path, monkeypatch):
    path, log = tmp_path/"dummy", tmp_path/"fixture-log"
    path.write_bytes(bytes(range(32)))
    monkeypatch.setattr(exam, "COMMITMENT", digest(path.read_bytes()))
    stream = np.random.Generator(np.random.PCG64(int.from_bytes(bytes(range(32)), "big")))
    expected = []
    for length in (6, 8, 10):
        for j in range(3, 8):
            group = []
            while len(group) < 4:
                row = stream.integers(3, size=length).tolist()
                pos = stream.permutation(length).tolist()
                for k in pos[:length//2-1]:
                    row[k] = j
                if row not in group:
                    group.append(row)
            expected.extend(group)
        row = stream.integers(3, size=length).tolist()
        for j, k in enumerate(stream.permutation(length)[:5], 3):
            row[k] = j
        expected.append(row)
    with opening(log, "dummy"):
        ops, lengths = exam.ladder(path, log)
    assert [row[:n].tolist() for row, n in zip(ops, lengths)] == expected
    for j in range(3, 8):
        keys = [sha256(f"domainus-rsi-c5/{j}/{x}".encode()).hexdigest() for x in range(8)]
        assert task.TABLE[j].tolist() == [sum(v < k for v in keys) for k in keys]


def test_report_on_complete_synthetic_layout(tmp_path):
    item = {m: .25 for m in (*comparison.METRICS, "exact@1", "unique", "alias_diversity",
                             "collision_fraction", "mean_token_entropy", "gap", "certified")}
    item.update(tp=500, fn=172, items=21, numerators=numerators(np.full(21, 32), np.ones(21)))
    rungs = {t: item for t in comparison.RUNGS}
    rungs["all"] = {**item, "items": 63, "tp": 1500, "fn": 516,
                    "numerators": numerators(np.full(63, 32), np.ones(63))}
    ranks = {"weights": {"w": 2.}, "activations": {"all": 1.5}}
    stress = {}
    for n in comparison.WIDTHS:
        size = 63*(128//n)
        bins = {name: dict(hits=0, groups=0, items=0, expected_hits=0.)
                for name in ("low", "high", "boundary")}
        stress[str(n)] = dict(groups=size, tp=size//4, fn=0, predicted_accuracy=.25,
                              strata=bins, bounded=True, predicted_gap=.01, gap=.02, accuracy=.25)
    rules = ("rank", "cap", "short5", "copy25", "perfect", "fallback")
    base = {"arm": "initial", "g": 0, "deployment_flops": BUDGET, "rungs": rungs, "ranks": ranks,
            "early_calls": 99, "stress": {r: stress for r in rules}, "proposal": {r: {"gap": 0} for r in rules}}
    cells = [base] + [{**base, "g": g, "arm": arm, "deployment_flops": (g+1)*BUDGET,
                       "stress": stress, "training": {"selected_valid": 30, "learned": 31, "selected": {"acceptance": .5}}}
                      for arm in ARMS+SEARCH for g in range(1, K+1)]
    for cell in cells:
        arm = cell["arm"]
        if arm in ("local50", "local0"):
            hits = [8]*8 if arm == "local50" else [7]*8
            cell["targets"] = {n: dict(counts=hits, trials=480, predicted=sum(hits)) for n in ("7", "8")}
        size = 63*128*(1+cell["g"] if arm in SEARCH else 1)
        cell.update(checks=size, grade_draws=0 if arm.endswith("perfect") else size*195)
        if not cell["g"]:
            cell.update(all_search_checks=size*(1+K), all_search_grades=size*195*(1+K))
    for seed in SEEDS:
        (tmp_path/str(seed)).mkdir()
        write(tmp_path/str(seed)/"rows.json", cells)
    result = report.analyze(tmp_path)
    assert len(encode(result)) and len(result["contrasts"]) == 90
    assert result["passed_of_90"] == 0 and not result["numeric_gates"]
    assert result["sampling"]["pass"] and not result["discovery"]["pass"]
    assert result["exposure"]["pass"] and len(result["exposure"]["tests"]) == 162
    assert result["sampling"]["checks"] == 5184
    assert len(result["guards"]["checks"]) == 96
    assert result["guards"]["checks"][0]["sample_gaps"] == [.02, .02]
    cells[1]["grade_draws"] = 0
    (tmp_path/str(SEEDS[0])/"rows.json").write_bytes(encode(cells))
    with pytest.raises(ValueError, match="verifier cost"):
        report.analyze(tmp_path)
