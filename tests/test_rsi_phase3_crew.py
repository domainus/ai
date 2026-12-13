"""Public, synthetic tests only."""
from itertools import combinations
import json
from math import comb, log

import numpy as np
import pytest

from research.llm_rsi.phase3 import crew, catalogue, crew_screen
from research.llm_rsi.phase3.domain import HERE


def brute(x, b):
    return [s for s in combinations(range(len(x)), b) if x[list(s)].any(0).all()]


def test_search_matches_exhaustive_and_respects_limit():
    rng = np.random.default_rng(440)
    counts = set()
    for b, r in ((2, 2), (3, 3), (4, 2)):
        for k in range(36):
            x = np.zeros((9, b*r), bool)
            for row in x:
                row[rng.choice(b*r, r, replace=False)] = True
            truth = brute(x, b)
            counts.add(bool(truth))
            h = rng.normal(size=len(x))
            for mode in (-2, -1, 0, 1, 4, 12):
                y, info = crew.attempt(x, [k, k+1], mode, 2000, h)
                assert (info[:, 0] == bool(truth)).all()
                if truth:
                    assert all(tuple(sorted(s)) in truth for s in y)
                _, tight = crew.attempt(x, [k, k+1], mode, 0, h)
                assert ((tight[:, 1] <= b) & (tight[:, 0] <= info[:, 0])).all()
                assert np.array_equal(tight[:, 0].astype(bool),
                                      (info[:, 1] == b) & (info[:, 0] == 1))
    assert counts == {False, True}


def test_one_sweep_and_public_market():
    for k in range(16):
        x, p = catalogue.supply(k, 12, 4, 8, .8, 2, k/16, k % 2 == 0)
        assert x[p].sum(0).tolist() == [1]*48
        f = catalogue.features(x)
        assert np.isfinite(f).all()
        # For unit weights the first return is proportional to 1/(d-1) on a fork.
        quick = crew.attempt(x, [k, k+32], -2, 12)
        slow = crew.attempt(x, [k, k+32], 1, 12)
        assert all(np.array_equal(a, b) for a, b in zip(quick, slow, strict=True))
        z = crew_screen.split(x, f)
        assert np.allclose(x.T@z, 0, atol=1e-9)
        assert np.allclose(z[:, :2], 0, atol=1e-9)


def test_additive_scores_cannot_discriminate_covers():
    x = np.array([[1,1,0,0], [0,0,1,1], [1,0,1,0], [0,1,0,1],
                  [1,0,0,1], [0,1,1,0], [0,1,1,0]], bool)
    choices = brute(x, 2)
    assert len(choices) == 4
    f = catalogue.features(x)
    z = crew_screen.split(x, f)
    d = (f-z)[np.array(choices)].sum(axis=1)
    assert np.allclose(d, d[0]) and np.linalg.norm(z) > 1e-3
    # One multiplier per job does affect a greedy truncation.
    a = np.array([[1,1,0,0], [0,0,1,1], [1,0,1,0], [1,0,1,0], [0,1,0,1]], bool)
    h = np.array([1., -2., 0., -3.])*log(2)
    ids = np.arange(12)
    plus, _ = crew.attempt(a, ids, 0, 0, a@h)
    minus, _ = crew.attempt(a, ids, 0, 0, -(a@h))
    assert any(set(s) != set(t) for s, t in zip(plus, minus, strict=True))


def test_additive_shift_can_cost_a_certificate_at_four_sweeps():
    edges = [(0,1)]*4+[(1,2)]+[(0,2)]*4+[(0,3)]+[(3,4)]*4+[(3,5)]*4+[(4,5)]
    a = np.zeros((len(edges), 6), bool)
    a[np.arange(len(edges))[:, None], edges] = True
    h = a@np.array([-2., 2., 2., 0., 0., 0.])
    for cover in brute(a, 3):
        assert h[list(cover)].sum() == 2
    w, raw = crew.attempt(a, [1], 4, 3)
    _, shifted = crew.attempt(a, [1], 4, 3, h)
    assert w.tolist() == [[4, 9, 18]]
    assert raw[0, :2].tolist() == [1, 3] and shifted[0, :2].tolist() == [0, 6]


def test_guards():
    m, _ = catalogue.supply(33, 5, 3, 8, .5)
    for bad in (m.astype(int), m[:0], m[:, :-1], ~m):
        with pytest.raises(ValueError):
            crew.attempt(bad, [3], 1)
    for prior in (np.zeros(len(m)+1), np.full(len(m), np.nan)):
        with pytest.raises(ValueError):
            crew.attempt(m, [3], 4, log_prior=prior)


def test_public_recount():
    path = HERE/"crew-screen.json"
    data = json.loads(path.read_text())
    rows = data["cases"]
    assert len(rows) == 256 and sum(r["successes"] for r in rows) == 628
    assert crew_screen.report(rows) == data["totals"]
    for n, count in {"Local":1733, "BP":565, "Co":870, "Anti":949, "Sign":1548}.items():
        assert sum(v[n][0] for v in data["totals"].values()) == count
    missed = 0
    for row in rows:
        for _, values in row["metrics"].values():
            c, a = (values[row["names"].index(name)][0] for name in ("Co", "Anti"))
            missed += comb(4-c, 2)*comb(4-a, 2)
    assert (768*36-missed) == 4208*4
