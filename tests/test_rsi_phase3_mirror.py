import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import mirror as m


def test_effective_dose():
    rng = np.random.default_rng(762)
    q = m.i.frame(rng)
    for a in m.DOSES:
        for error in (0., .25, .7, 1.):
            base, goal = m.directions(q, a, np.array([1, -1]), error)
            c, b = m.i.intercept(a+(1-a)*error)
            np.testing.assert_allclose(np.linalg.norm(base, axis=1), c, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(goal, axis=1), 1., atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(goal-base, axis=1), b, atol=1e-6)
            np.testing.assert_allclose((goal-base)@q[:3].T, 0., atol=1e-6)


def test_offdiagonal_estimator_and_regroup():
    rng = np.random.default_rng(689)
    z = m.t.direction(rng.standard_normal((3, 2, 12, 5)))
    z[1, 0, 4:] = 0.
    z[2] = 0.
    p, w, c = m.measure(z).T
    for j, pair in enumerate(z):
        within = [np.dot(u, v) for row in pair for i, u in enumerate(row)
                  for k, v in enumerate(row) if i != k]
        cross = [np.dot(u, v) for u in pair[0] for v in pair[1]]
        assert np.mean(within) == pytest.approx(w[j])
        assert np.mean(cross) == pytest.approx(c[j])
        assert np.sum(pair**2)/24 == pytest.approx(p[j])
    one, even = m.sums(z)
    np.testing.assert_allclose(one.sum(1), even.sum(1))
    np.testing.assert_allclose(even[:, 0], z[:, 0, :6].sum(1)+z[:, 1, 6:].sum(1))
    assert m.fit(m.measure(z)[2:], True)["rate"] == 0.


def test_unrestricted_linear_optimum_and_forecasts():
    rng = np.random.default_rng(157)
    for _ in range(100):
        h = rng.normal(size=6)
        g = rng.normal(size=6)
        v = rng.uniform(.05, 1., 6)
        t = np.linalg.solve(np.diag(v)+np.outer(h, h)+np.outer(g, g), h)
        risk = (1-t@h)**2+(t@g)**2+v@(t*t)
        assert risk+1e-10 >= 1/(1+np.sum(h*h/v))
    rows = json.loads(m.i.FORECAST.read_bytes())["rows"]["64"]
    for a, cell, vals in zip(m.DOSES[1:3], rows[6:8], ((.44752, .57652), (.41210, .43448)), strict=True):
        f = cell["mean"]
        r = a/cell["a"]
        h = np.full(m.L, f*np.sqrt(r))
        for both, forecast in enumerate(vals):
            g = np.full(m.L, f*np.sqrt(1-r))
            if both:
                g[::2] *= -1
            b = (cell["hit"]-f*f)*np.eye(m.L)+np.outer(h, h)+np.outer(g, g)
            t = np.linalg.solve(b, h)
            assert h@t == pytest.approx(forecast, abs=5e-6)
            np.testing.assert_allclose(t, t.mean())
