"""Mutation tests on public fixtures. No access to any real ladder."""

import copy

import numpy as np
import pytest

from research.llm_rsi import experiment as ex
from research.llm_rsi.design import LENGTHS, SEEDS, TRAINED
from research.llm_rsi.evaluate import search_rows
from research.llm_rsi.policy import HORIZON
from research.llm_rsi.prepare import PILOTS, selected_steps
from research.llm_rsi.records import encode, write


def test_pilot_rule_and_rejection(tmp_path):
    curves = np.zeros(32)
    curves[:3] = [.25, .35, .35]
    pilot = {"seeds": {s: {"curve": curves.tolist()} for s in PILOTS}, "steps": 16,
             "mean": np.mean([curves]*3, axis=0).tolist()}
    write(tmp_path / "pilot.json", pilot)
    assert selected_steps(tmp_path) == 16
    pilot["steps"] = 24
    (tmp_path / "pilot.json").write_bytes(encode(pilot))
    with pytest.raises(ValueError, match="warm start"):
        selected_steps(tmp_path)


def test_perfect_search_almost_sure_is_finite(tmp_path):
    p = np.array([.999, .99999])
    shape = 2, 128, 6, HORIZON
    pool = {k: np.zeros(shape) for k in ("logp", "entropy", "kl")}
    pool["tokens"] = np.zeros(shape, np.uint8)
    truth = np.ones(shape[:3], bool)
    choices = {("search_perfect", 5): np.zeros(shape[:2], int)}
    first = {"p": p, "upper": p, "greedy": np.ones(2, bool)}
    rows = search_rows(pool, truth, truth.astype(np.uint8), choices, first, np.array([3, 3]), tmp_path, {})
    assert np.isfinite(rows[0]["rungs"]["all"]["selected_kl_exact"])


def test_receipt_census_and_tampering(tmp_path):
    log = tmp_path / "fixture.jsonl"
    binding = {"fixture": 1}
    rows = [dict(event="begin", binding=binding), dict(event="read_seed", expected=ex.COMMITMENT),
            dict(event="construct_ladder")]
    cells = [("initial", 0)] + [(a, g) for a in TRAINED for g in range(1, len(LENGTHS)+1)]
    files = {}
    for rep in ("primary", "recheck"):
        for s in SEEDS:
            files[str(s)] = {}
            for a, g in cells:
                filename = "initial.npz" if g == 0 else f"{a}/model_{g}.npz"
                files[str(s)][filename] = f"{s}-{a}-{g}"
                rows.append(dict(event="score", prompts=63, prompt_hash="ops", replica=rep, seed=s,
                                 arm=a, g=g, model=files[str(s)][filename], draws=128 if g else 768,
                                 tokens_hash=f"tokens-{s}-{a}-{g}"))
    rows.extend([dict(event="release_seed"), dict(event="complete")])

    def check(records):
        log.write_bytes(b"".join(map(encode, records)))
        return ex.check_access(log, {"training": {"files": files}}, binding, "ops")

    assert check(rows) == 1312
    for key in ["model", "tokens_hash", "draws", "prompt_hash"]:
        bad = copy.deepcopy(rows)
        bad[-3][key] = "changed"
        with pytest.raises(ValueError):
            check(bad)
    for bad in (rows[:-1], rows[:5] + rows[6:], rows[:5] + rows[4:]):
        with pytest.raises(ValueError):
            check(bad)
