import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import innovation as m, witness as w


def test_rank_ceiling_and_attainment():
    rng = np.random.default_rng(331)
    rows = m.frame(rng).astype(float)
    u, v = rows[::2], rows[1::2]
    j = u.T@v - v.T@u
    for k in range(1, len(u)+1):
        b = u[:k].T@v[:k]-v[:k].T@u[:k]
        assert np.sum(b*j) == pytest.approx(2*k)
        inputs = rng.standard_normal((2, 1, k, len(j)))
        c = w.teach(*inputs, np.ones((1, k), bool))[0]
        left = np.linalg.svd(inputs[:, 0].reshape(-1, len(j)), full_matrices=False)[2].T
        bound = np.linalg.norm(left.T@j@left, ord="nuc")
        assert abs(np.sum(c*j)) <= bound+1e-5 <= 2*k+2e-5
        np.testing.assert_allclose(c, left@(left.T@c@left)@left.T, atol=1e-11)


def test_all_archived_count_bounds():
    record = json.loads(w.OUT.read_bytes())
    counts = {k: np.array(x)[:, 0] for k, x in record["stats"].items()}
    for k in w.CAPS:
        for a in ("G0", "G6"):
            counts[f"{a}.cut.{k}"] = np.minimum(counts[f"G0.{k}"], counts[f"G6.{k}"])
    counts["Privileged"] = np.full(w.COUNT, w.BOARDS)
    assert set(counts) == set(record["rows"])
    for k, count in counts.items():
        assert np.all(np.abs(record["rows"][k]["align"]) <= np.minimum(1, 2*count/m.D)+1e-5)


def test_reduction_and_projection():
    rng = np.random.default_rng(991)
    axes = m.frame(rng)
    for a in m.DOSES:
        z, rank, truth = m.space(rng, a, 16, axes)
        c, q = m.intercept(a)
        first = (rank/c).reshape(len(z), -1)
        b = z@axes[3]
        np.testing.assert_allclose(first*c+b*q, truth.reshape(len(z), -1), atol=2e-6)
        path = truth.argmax(-1)
        path[-1] = -1
        r = m.residual(z, path, axes)
        np.testing.assert_array_equal(r[-1], 0.)
        np.testing.assert_allclose(r@axes[:3].T, 0., atol=1e-6)
        coords = (z@axes[3:].T).reshape(len(z), m.K, m.M, -1)
        chosen = coords[np.arange(len(z))[:, None], np.arange(m.K), path]
        oracle = m.t.direction((chosen-coords.mean(2)).sum(1))
        np.testing.assert_allclose(oracle[:-1], r[:-1]@axes[3:].T, atol=1e-6)
    with pytest.raises(ValueError):
        m.intercept(1.1)


def test_easy_perfect_and_blind_selection():
    rng = np.random.default_rng(723)
    for axes in (None, m.frame(rng)):
        table = m.batch(rng, 0., 64, axes)
        np.testing.assert_array_equal(table[:, :2], 1.)
        np.testing.assert_array_equal(table[:, -1], m.K)
    rows = [dict(a=a, mean=a*(1-a), hit=1., dot=(a*(1-a))**2,
                 blind=(a*(1-a))**2, info=(a*(1-a))**2) for a in m.DOSES]
    assert m.check({"16": rows}, {"16": rows})["16"]["passed"]
    rows[0]["blind"] = 1.
    assert not m.check({"16": rows}, {"16": rows})["16"]["passed"]
