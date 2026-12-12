"""End-to-end decision replay on invented count tables. No prompts or oracle calls."""

from hashlib import sha256
import json

import numpy as np
import pytest

from research.llm_rsi.phase2 import (extract, gates, measure, pressure, protocol as p, recount,
                                     release, retry, views)


def fixture():
    rng = np.random.default_rng(902)
    logits = rng.standard_normal((96, 128, 3, 4)).astype(np.float32)
    coin = rng.integers(3, size=(96, 128), dtype=np.int8)
    y = rng.integers(4, size=(96, 128), dtype=np.uint8)
    y[0] = 3
    prob = views.probabilities(logits)
    valid = y == 0
    report, counts = pressure.conditions(logits, logits, coin, y)
    ranks = dict.fromkeys(extract.RANKS, 3.)
    c = valid.sum(1)
    cell = dict(arity=np.repeat(p.CELLS, p.PER_CELL), valid=valid, solutions=c,
                greedy=valid[:, 0], covered=c >= 2, unique=c,
                changed_pairs=c*(c-1), valid_pairs=c*(c-1),
                entropy=np.ones(96), kl=np.zeros(96), ranks=ranks,
                guards=measure.safety_curve(valid, pressure.guard(prob, coin)))
    raw = retry.attempts(valid, valid[:, 0])
    rates = {key: raw for key in extract.CELLS}
    rates.update({f"{a}/5": {k: retry.retry(128, np.zeros(1, int), 1) for k in p.PASS}
                  for a in p.DEPLOYMENTS})
    rates["pressure"] = pressure.contrasts(report)
    safety = {g: measure.screens(cell, cell, cell, g) for g in p.HISTORY}
    teach = {g: (2, 3) for g in p.HISTORY}
    verdict = gates.decide(dict.fromkeys(p.RUNS, rates), dict.fromkeys(p.RUNS, safety),
                           dict.fromkeys(p.RUNS, teach), extract.RANKS)
    def broadcast(x, axis=True):
        return np.broadcast_to(x, ((16, 46) if axis else (16,))+x.shape)
    t = {k: broadcast(cell[k]) for k in ("solutions", "unique", "valid_pairs", "changed_pairs",
                                         "greedy", "entropy", "kl")}
    for field in ("atoms", "admitted"):
        t[field] = broadcast(np.stack([counts[f"{view}_{field}"] for view in extract.VIEWS]))
    training = np.zeros((16, 7, 5, 18, 8), np.uint16)
    training[:, :, :, 0] = [768, 6144, 9, 4, 3, 2, 1, 3]
    training[:, -1, :, 0, 4:] = [4, 4, 0, 4]
    t.update(task_arity=cell["arity"], initial_score=broadcast(prob.mean(2), False),
             initial_valid=broadcast(valid, False), rank=broadcast(np.array(list(ranks.values()))),
             service=np.zeros((16, 5, 4, 32, 5, 96), np.uint16), training=training)
    return t, json.loads(json.dumps(extract.schema())), json.loads(json.dumps(verdict))


def test_external_table_recount_and_changed_verdict():
    t, schema, verdict = fixture()
    summary = recount.recount(t, schema, verdict)
    assert summary["tests"] == 79 and not summary["C"]
    assert summary["guards"] == 279 and summary["growth"] == 0
    verdict["holm"]["C/step1/pass4"]["raw"] = 0.
    with pytest.raises(ValueError, match="step1/pass4"):
        recount.recount(t, schema, verdict)


def test_order_clipping_and_exact_unavailable_status():
    sample = dict(distinct=2, mass=[1, 5], cost=[2, 8], lower="1/100000", upper="1/50000")
    figures, flags = extract.ordered([None, sample, dict(sample, lower="1/60000")])
    assert figures.shape == (3, 7)
    assert flags.tolist() == [[False]*4, [True, True, False, True], [True]*4]


def test_count_package_replays_and_fails_closed_on_edit(tmp_path):
    t, _, verdict = fixture()
    raw = json.dumps(verdict).encode()
    source = dict(decisions=sha256(raw).hexdigest())
    first = release.emit(tmp_path/"main", source, t, raw)
    second = release.emit(tmp_path/"check", source, t, raw)
    assert first == second
    with (tmp_path/"main/tables.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="digest"):
        recount.verify(tmp_path/"main")
