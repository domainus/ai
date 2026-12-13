import numpy as np
import pytest

from research.llm_rsi.phase3 import autodidact as u, self_update as r


class Writer:
    def propose(self, key, g):
        return dict(raw=["+1W+3C+7R|", "+2R-3D+4B|", "+1F+2T-8S|",
                         "+2T+2O-1D|", "+3R+4B-1W|", "+6C-4S+5O|"])


def test_response_and_exchangeability():
    cost = np.array([[53, 10, 20], [53, 11, 19], [53, 11, 53]])
    table = u.responses(cost)
    assert table[0] == pytest.approx([2/3, -83/3, 2/9, 1/3, (1/3+1/2)/3])
    assert table[1, 2] == pytest.approx(1/9)
    assert table[2, 2] == pytest.approx(-1/3)
    # The first candidate wins vs two on column 2 and splits column 3.
    x = np.array([[2, 2, 4], [0, 2, 4], [0, 6, 7]])
    a = u.bank([(x, cost)])
    assert np.allclose(a, u.bank([(x[::-1], cost[::-1, ::-1])]))
    assert np.allclose(u.bank([(x, np.full_like(cost, 53))]), 0)
    assert np.allclose(u.update(u.BASE, u.BASE, np.zeros((10, 10))), u.BASE)
    with pytest.raises(ValueError):
        u.responses(np.array([[54, 52]]))


def test_aligned_nesting_and_direction_budget():
    rng = np.random.default_rng(2413)
    courses = [[(rng.normal(size=(i, 7)), rng.integers(1, 54, size=(3, 4, i)))
                for i in range(5, 9)] for _ in range(2)]
    programs = u.trials(u.BASE, u.directions(Writer().propose(0, 0)))
    assert programs.shape == (12, 10)
    for n in (1, 4):
        y = r.evidence(courses, programs, n)
        bank = r.study(courses[0], n)
        for j, actor in enumerate(programs):
            model = u.update(actor, 0, bank)
            rows = []
            for x, c in courses[1]:
                which = np.argmax([row @ model for row in u.standard(x)])
                rows.extend(c[:, :n, which].ravel())
            assert y[j].tolist() == rows


def test_static_uses_the_same_ledger_until_first_intervention(monkeypatch):
    rng = np.random.default_rng(6243)
    panels = [([(rng.normal(size=(6, 7)), rng.integers(22, 62, size=(3, 4, 6)).clip(max=53))
               for _ in range(n)], str(n)) for n in (6, 15)]
    monkeypatch.setattr(r, "STEPS", 2)
    monkeypatch.setattr(r, "panel", lambda key: tuple(zip(*panels)))
    logs = r.train(Writer(), 910)
    for reg in r.REGIMES:
        first, second = (g[reg] for g in logs)
        assert first["self"] == first["static"]
        assert second["self"]["observed"] == second["static"]["observed"]
        assert second["self"]["same_state_step_from_base"] == second["static"]["after"]
        assert r.contrast(logs, reg) == 2
    assert r.BONUS*len(r.RUNGS)*r.ATTEMPTS >= 2*r.intervene.SMALL
