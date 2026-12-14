from fractions import Fraction
from functools import cache

import numpy as np
import pytest
import torch

from research.llm_rsi.phase3 import shuttle as m, shuttle_ballot as b
from research.llm_rsi.phase3 import shuttle_school as s, shuttle_update as u


def test_fixed_witness_moving_contests():
    grid = m.Grid(4, 2)
    board = (4, 3, 7, 6, 5, 0, 1, 2)
    word = [(4, 5), (3, 7), (2, 6), (1, 2), (6, 7), (2, 3), (0, 4)]
    job = s.Job.build(grid, board, None)
    _, marked = s.answer(job, word)
    tab = job.walk.table
    moves = tab.task.facts[tab.ops[:, :2], 1]

    @cache
    def wins(state):
        return state == grid.home or any(wins(m.swapped(state, a)) for a in grid.moves(state))

    # Force each of the only two marked continuations after (12,0).
    for choice, target in ((5, Fraction(2, 9)), (9, Fraction(2, 3))):
        z = np.zeros(len(marked))
        z[choice] = 100
        order, rows = b.present(job.walk, marked, z, 1)
        assert order[:3].tolist() == [12, 0, choice]
        assert grid.verify(board, moves[order])
        state, value = board, Fraction(1)
        for e, row in zip(order, rows, strict=True):
            options = row[row >= 0]
            assert e in options and marked[e] == 1
            assert all(wins(m.swapped(state, moves[i])) for i in options)
            value *= Fraction(int(marked[options].sum()), len(options))
            state = m.swapped(state, moves[e])
        assert value == target
    marked[12] = 0
    with pytest.raises(ValueError):
        b.present(job.walk, marked, z, 1)
    marked[4] = 1
    with pytest.raises(ValueError):
        b.present(job.walk, marked, z, 1)


def tiny():
    rng = torch.Generator().manual_seed(7351)
    return (torch.randn(10, 4, generator=rng), torch.tensor([1, 0, 1, 0, 1], dtype=torch.bool),
            torch.tensor([0, 2, 3, 1, 4]), torch.tensor([0, 0, 0, 1, 1]), 2)


def test_marked_mass_and_second_gradient():
    _, y, a, r, n = tiny()
    z = torch.tensor([11., 12., -8., -9., -12.], dtype=torch.float64, requires_grad=True)
    expected = -(z[[0, 2, 3]].softmax(0)[:2].sum().log()+z[[1, 4]].log_softmax(0)[1])/2
    assert torch.allclose(b.cost(z, y, a, r, n), expected)
    assert torch.autograd.gradgradcheck(lambda q: b.cost(q, y, a, r, n), (z,))


def test_unroll_reset_and_full_meta_gradient():
    phi = torch.zeros(7, 7, requires_grad=True)
    panel = [tiny()]*3
    a = u.pupil(phi, panel, 1, learn=True, hidden=5)
    c = u.pupil("adam", panel, 1, hidden=5)
    assert all(torch.equal(x, y) for x, y in zip(a, c))
    direction = torch.randn(7, 7, generator=torch.Generator().manual_seed(4))
    grad = torch.autograd.grad(u.loss(a, tiny()), phi)[0]

    def score(scale):
        return u.loss(u.pupil(phi+scale*direction, panel, 1, hidden=5), tiny()).item()

    assert (grad*direction).sum().item() == pytest.approx((score(.001)-score(-.001))/.002, abs=.0003)
    changed, _ = u.advance(phi, phi, grad, (0, 0, 0), .003)
    assert changed.norm().item() > 0
    assert any(not torch.equal(x, y) for x, y in zip(a, u.pupil(changed, panel, 1, hidden=5)))
