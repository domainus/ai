"""Small cases of route relabeling, paired sampling and graph training."""
from random import Random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from research.llm_rsi.phase3 import shuttle_school as s
from research.llm_rsi.phase3 import shuttle_fit as f
from research.llm_rsi.phase3 import shuttle_learn as trial
from research.llm_rsi.phase3.shuttle_net import Graph, Rule


@pytest.fixture(scope="module")
def practice():
    return s.panel(9360, 6, 55, 12)


def test_literal_witness_and_replayed_answer(practice):
    sample = list(s.fresh(9360, 6, 55, len(practice)))
    for job, (board, path) in zip(practice, sample, strict=True):
        assert board == job.board
        _, y = s.answer(job, path)
        assert y.sum() == job.length
        with pytest.raises(ArithmeticError):
            s.answer(job, path[:-1])
        out = job.run(job.prior, job.keys, record=True)
        for i in np.flatnonzero(out.stats[:, 0]):
            _, learned = s.answer(job, out.paths[i])
            assert np.array_equal(learned.numpy(), out.trace[i, :, 6])


def test_turn_failed_search_into_certificate(practice):
    misses = 0
    for job in practice:
        out = job.run(job.prior, job.keys, record=True)
        for i in np.flatnonzero(out.stats[:, 0] == 0):
            board, path = s.fragment(job, out.leaf[i])
            assert job.grid.verify(board, path)
            assert not job.grid.verify(job.board, path)
            new, full = s.grow(job.grid, board, path, job.length, Random(i.item()))
            assert full[-len(path):] == path
            assert len(path) <= len(full) <= job.length and job.grid.verify(new, full)
            misses += 1
    assert misses
    cases, info = s.lessons(practice, 9360, None)
    assert len(cases) == len(practice) == info["work"][0]+info["relabeled"]
    grid = s.m.Grid(2, 1)
    assert s.grow(grid, (1, 0), [(0, 1)], 3, Random(0)) == ((1, 0), [(0, 1)])


@pytest.mark.parametrize("qwen", [False, True])
def test_disjoint_batch_preserves_predictions_and_gradients(practice, qwen):
    torch.manual_seed(3)
    rule = Rule(torch.randn(729, 16) if qwen else None)
    graphs = [job.graph for job in practice[:3]]
    separately = torch.cat([rule(g) for g in graphs])
    together = rule(Graph.batch(graphs))
    torch.testing.assert_close(together, separately)
    a = torch.autograd.grad(together.mean(), tuple(rule.parameters()))
    b = torch.autograd.grad(separately.mean(), tuple(rule.parameters()))
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-4)
    copy = f.snapshot(rule)
    assert rule.digest() == copy.digest()
    assert copy.vectors is rule.vectors
    with torch.no_grad():
        rule.first.bias.add_(1.)
    assert rule.digest() != copy.digest()


def test_teacher_freeze_and_screen(practice):
    inputs = [practice]*4
    vectors = torch.randn(729, 12)
    a, _ = f.fit("live", inputs, vectors, steps=1, key=9360)
    b, _ = f.fit("early", inputs, vectors, steps=1, key=9360)
    assert [x.digest() for x in a[:3]] == [x.digest() for x in b[:3]]
    arms = {*trial.BASE, "numeric", "extra", *(f"g{i}" for i in range(7))}
    data = {k: dict(rates=[.2, .4, .5], star=[0, 0, 100], false_accepts=0) for k in arms}
    for i in range(2, 7):
        data[f"g{i}"].update(rates=[.2+.03*i, .5, .6], star=[128, 132, 140])
    assert trial.screen(data)["passed"]
    data["early"]["rates"] = data["g6"]["rates"]
    assert not trial.screen(data)["passed"]
