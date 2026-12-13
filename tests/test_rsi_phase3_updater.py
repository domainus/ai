"""Causal interventions and finite-sample identities on small public fixtures."""
import numpy as np

from research.llm_rsi.phase3 import updater as u
from research.llm_rsi.phase3.profile_batch import dot, unit
from research.llm_rsi.phase3.updater_replay import twice


def test_gradient_weights_only_the_validation_side():
    rng = np.random.default_rng(314)
    x = rng.normal(size=(4, 7, 3, 5))
    y = rng.normal(size=(4, 7, 3, 9))
    w = u.axis(4, 9)
    g = u.teach(x, y, w)
    r, q = rng.normal(size=(2, 4, 5))
    def objective(v):
        return dot(u.apply(x, v), u.apply(y, w)).mean(1)
    np.testing.assert_allclose(objective(r+q)-objective(r), dot(g, q))
    assert np.array_equal(u.teach(x, y, -w), -g)


def test_recurrence_is_a_matrix_iteration():
    rng = np.random.default_rng(77)
    start = u.axis(3, 7)
    pairs = [(rng.normal(size=(3, 5, 3, 7)), rng.normal(size=(3, 5, 3, 7)),
              rng.normal(size=(3, 5, 3))) for _ in range(6)]
    trial = u.fit(pairs, start)
    w = start
    for i, (x, y, _) in enumerate(pairs):
        c = np.einsum("nbdi,nbdj->nij", x, y)
        g = ((c+c.swapaxes(1, 2))@w[..., None])[..., 0]
        w = unit(w+unit(g))
        np.testing.assert_allclose(w, trial[f"G{i+1}"], atol=1e-14)
    other = u.fit([(x, y, -v) for x, y, v in pairs], start)
    for a in trial:
        if a == "oracle":
            assert not np.allclose(other[a], trial[a])
        else:
            assert np.array_equal(other[a], trial[a])


def test_conditional_second_moments_match_reports():
    rng = np.random.default_rng(123)
    d, p, n, m, b = 3, 4, 6, 5, 2
    rows = 10000
    target = u.axis(rows, p)
    w = u.axis(rows, 5)
    for rho, q in ((-1., .95), (.55, .85), (.0, .9)):
        theta = u.panel(rng, rows, 5, rho)
        v = unit(rng.normal(size=(rows, b, d)))
        x = u.tape(rng, target, v, n, q)
        y = u.tape(rng, theta, v, m, q)
        g = u.teach(x, y, w)
        mean, var, orthogonal = u.teach_moments(rho, d, p, n, m, b, q)
        assert abs(g[:, 0].mean()-mean) < 5*np.sqrt(var/rows)
        assert abs(g[:, 0].var()/var-1) < .08
        assert abs((g[:, 1:]**2).sum(1).mean()/orthogonal-1) < .08


def test_rotation_and_fixed_challenger():
    rng = np.random.default_rng(43)
    w = unit(rng.normal(size=(3, 9)))
    theta = unit(rng.normal(size=(3, 9)))
    # Reflect the teacher about the direction of calibration.
    other = 2*theta*dot(theta, w)[:, None]-w
    u0 = unit(rng.normal(size=(3, 5, 3)))
    y = u.tape(rng, theta, u0, 7, .9)
    x = u.tape(rng, u.axis(3, 4), u0, 7, .9)
    rotated = 2*u.apply(y, theta)[..., None]*theta[:, None, None]-y
    np.testing.assert_allclose(u.teach(x, y, w), u.teach(x, rotated, other), atol=1e-14)
    b = y.reshape(3, -1, 9)
    c = b.swapaxes(-1, -2)@b/5 - np.eye(9)*.25
    np.testing.assert_allclose(twice(y, w, .25), unit((c@c@w[..., None])[..., 0]))
