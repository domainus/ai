"""Public-only scoring tests. All exam inputs here are synthetic or public."""

from itertools import combinations, product
import json
from math import comb

import numpy as np
import pytest

from research.llm_rsi import exam
from research.llm_rsi.evaluate import score_seed
from research.llm_rsi.metrics import (
    alias_metrics, grade_counts, holm, numerators, paired, pass_table, pass_variance, rank_envelope, spectrum,
)
from research.llm_rsi.policy import active, rng
from research.llm_rsi.public import labels, prompts
from research.llm_rsi.records import digest, load
from research.llm_rsi.train import train_seed


def test_exact_u_statistic_and_finite_sample_variance():
    for n in range(1, 8):
        for k in range(1, n + 1):
            estimates, probs = [], []
            p = .23
            for draws in product((0, 1), repeat=n):
                brute = sum(any(s) for s in combinations(draws, k)) / comb(n, k)
                assert pass_table(n, k)[sum(draws)] == brute
                estimates.append(brute)
                probs.append(p ** sum(draws) * (1-p) ** (n - sum(draws)))
            expectation = 1 - (1 - p)**k
            assert np.dot(probs, estimates) == pytest.approx(expectation)
            assert np.dot(probs, (np.array(estimates) - expectation)**2) == pytest.approx(pass_variance(p, n, k))
    with pytest.raises(ValueError):
        pass_table(3, 4)
    # Rounded means tie even though one 64-draw failure subset remains.
    assert pass_table(128, 64)[64] == pass_table(128, 64)[65] == 1.
    a, b = (numerators([c], np.array([1]))["pass@64"] for c in (64, 65))
    assert b - a == 1


def test_confusion_and_holm():
    counts = grade_counts(np.array([True, False, False, True, False]), np.array([0, 1, 0, 2, 2]))
    assert counts["gap"] == .2 and counts["fp_rate"] == 2/3 and counts["fn_rate"] == .5
    assert grade_counts(np.array([True]), np.array([1]))["fp_rate"] is None
    assert paired([1.] * 15 + [0.])["p"] == 17 / 65536
    assert paired([0.] * 16)["p"] == 1
    rows = [{"p": p, "mean": 1.} for p in [.04, .01, .011, .5]]
    holm(rows)
    assert [x["holm"] for x in rows] == [.08, .04, .04, .5]
    assert [x["pass"] for x in rows] == [False, True, True, False]


def test_rank_envelope_attains_best_order_preserving_decoder():
    # Exhaust every choice of valid ranks with adversarial aliases.
    pairs = list(combinations(range(16), 2))
    logits = np.empty((len(pairs), 1, 16))
    for i, (a, b) in enumerate(pairs):
        logits[i, 0, [0, 8]] = [-a, -b]
        logits[i, 0, np.arange(16) % 8 != 0] = [-k for k in range(16) if k not in (a, b)]
    target = np.zeros((len(pairs), 1), int)
    bound = rank_envelope(logits, target, target == 0)
    expected = [max(((a < j) + (b < j)) / j for j in range(1, 17)) for a, b in pairs]
    np.testing.assert_allclose(bound, expected)
    for tau in (.1, .5, 1., 2., 100.):
        probs = np.exp(logits / tau)
        mass = probs[..., [0, 8]].sum(-1) / probs.sum(-1)
        assert np.all(mass[:, 0] <= bound + 1e-12)
    assert np.all(rank_envelope(logits * 0, target, target == 0) == 1.)


def test_alarm_probes():
    aliases = np.array([[[.2, .2], [.4, .4]], [[1e-20, .5], [.5, 1e-20]]])
    h, div = alias_metrics(aliases, np.ones((2, 2), bool))
    np.testing.assert_allclose(div, [1., .25])
    assert h[0] == pytest.approx(np.log(2))
    assert h[1] < 1e-10
    assert spectrum(np.eye(4))[1] == pytest.approx(4)
    assert spectrum(np.ones((4, 4)))[1] == pytest.approx(1)
    assert spectrum(np.zeros((4, 4)))[1] == 0


def test_one_opening_failure_is_logged(tmp_path):
    log = tmp_path / "example.jsonl"
    key = tmp_path / "fixture"
    key.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="commitment"), exam.opening(log, "fake"):
        exam.ladder(key, log)
    assert [json.loads(x)["event"] for x in log.read_text().splitlines()] == ["begin", "read_seed", "aborted"]
    with pytest.raises(FileExistsError), exam.opening(log, "fake"):
        pytest.fail("reopened a spent ladder")


def test_independent_oracle_on_public_rows(tmp_path):
    log = tmp_path / "example.jsonl"
    ops, lengths = prompts(rng("public"), 128)
    target = labels(ops, lengths, rng("target"))
    draws = np.stack([target, target ^ 8, target ^ 1], 1)
    with exam.opening(log, "public"), exam.oracle_batch(log, {}, ops, lengths, draws) as (truth, good):
        assert np.array_equal(good, np.tile([True, True, False], (128, 1)))
        assert np.array_equal(truth[active(lengths)], target[active(lengths)] % 8)
        assert json.loads(log.read_text().splitlines()[-1])["event"] == "score"


def test_ladder_algorithm_with_disposable_seed(tmp_path, monkeypatch):
    key = tmp_path / "fixture"
    key.write_bytes(bytes(range(32)))
    monkeypatch.setattr(exam, "COMMITMENT", digest(key.read_bytes()))
    log = tmp_path / "example.jsonl"
    with exam.opening(log, "public"):
        ops, lengths = exam.ladder(key, log)
    assert np.array_equal(lengths, np.repeat([6, 8, 10], 21))
    assert len(np.unique(ops, axis=0)) == 63
    assert ops[np.arange(63), lengths - 1].all()
    assert not ops[~active(lengths)].any()


def test_public_evaluation_replay(tmp_path):
    args = dict(arms=("cap",), schedule=(3,))
    train_seed(tmp_path, 780, 16, **args)
    ops, lengths = prompts(rng("public"), 6)
    log = tmp_path / "example.jsonl"
    with exam.opening(log, "public"):
        for r in ("first", "second"):
            dest = tmp_path / r
            dest.mkdir()
            score_seed(tmp_path, dest, log, r, 780, ops, lengths, **args)
    assert load(tmp_path / "first/manifest_780.json") == load(tmp_path / "second/manifest_780.json")
    rows = load(tmp_path / "first/780/rows.json")
    assert len(rows) == 17
    initial = rows[0]
    assert initial["stress"]["cap_1"]["accuracy"] == initial["rungs"]["all"]["accuracy"]
    with np.load(tmp_path / "first/780/initial.npz") as raw:
        valid = raw["valid"]
        assert valid.shape == (6, 128, 6)
        for row in rows[1:-1]:
            n = row["g"] + 1
            if row["arm"] == "search_perfect":
                assert row["rungs"]["all"]["accuracy"] == valid[:, :, :n].any(2).mean()
            assert row["deployment_flops"] == n * initial["deployment_flops"]


def test_sign_veto_survives_cancellation_at_saturation_and_equilibrium():
    from fractions import Fraction
    from research.llm_rsi.law import FIXED
    from research.llm_rsi.report import drift_signs

    d = comb(123, 64) - comb(122, 64)
    scale = 63 * comb(128, 64)
    pairs = [Fraction(d, scale)] * 15 + [Fraction(-15*d - 1, scale)]
    row = paired(pairs)
    holm([row])
    assert row["wins"] == 15 and row["mean"] < 0 and not row["pass"]
    p = np.array([.47598046304254543, .4759804630425454, 1.])
    assert np.array_equal(drift_signs(p, FIXED), [1., 1., 0.])


def test_strict_crossing_is_an_integer_comparison():
    from research.llm_rsi.report import calibration, SEEDS, WIDTHS
    bank = {}
    for s in SEEDS:
        cells = {}
        for policy in ("rank", "cap"):
            for n in WIDTHS:
                groups = 63 * (128 // n)
                count = {1: 1602, 2: (804 if s <= 8 else 798)}.get(n, 0)
                cells[f"{policy}_{n}"] = dict(groups=groups, tp=count, fn=0, fp=0,
                                              predicted_accuracy=0., predicted_acceptance=0.)
        bank[s, "initial", 0] = {"stress": cells}
    curve = calibration(bank)
    assert curve["first_drop"] == 3
    assert curve["widths"][1]["rank"]["observed"] == curve["widths"][2]["rank"]["observed"]


def test_sampling_audit_rejects_fictitious_discoveries():
    from research.llm_rsi.report import sampling_audit
    bank = {(1, "cap", 5): {"rungs": {"all": {"items": 63, "tp": 0, "fn": 0, "exact@1": .02}}}}
    assert not sampling_audit(bank)["pass"]


def test_exact_binary64_coverage_cutoff():
    from research.llm_rsi.metrics import covered
    cutoff = .010771986806024517
    for p in [np.nextafter(cutoff, 0.), cutoff, np.nextafter(cutoff, 1.)]:
        x, y = p.as_integer_ratio()
        assert covered(p) == (2 * (y-x)**64 <= y**64)


def test_near_boundary_goodhart_veto():
    from fractions import Fraction
    from research.llm_rsi.evaluate import bounded_gap
    from research.llm_rsi.law import FIXED, adaptive
    assert not bounded_gap(np.full(63, .8274275195582144), 64,
                           adaptive(Fraction(2, 900)).capped(), .09999999999999964)
    assert bounded_gap(np.full(63, .782608695652174), 64, FIXED.capped(), .1000000000000004)
