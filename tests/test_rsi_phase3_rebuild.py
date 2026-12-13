import numpy as np
import pytest

from research.llm_rsi.phase3 import rebuild as r, rebuild_fit as f


def test_start_and_empty_classes():
    y = r.axes("public-fixture", 5)
    tape, log, states = r.collect("public-fixture", y, [])
    assert all(8*5*r.K <= cost <= 8*5*r.CAP and n >= target
               for n, target, cost in log)
    np.testing.assert_allclose(r.execute([], tape.records, 5), states[-1])
    for sign in (1, -1, 0):
        subset = tape.records.sign == sign
        rec = r.Records(*(v[subset] for v in vars(tape.records).values()))
        x = r.initial(rec, 5)
        for j in range(5):
            v = rec.owner == j
            mat = np.stack([np.full(v.sum(), r.A), rec.sign[v]*r.B], 1)
            design = np.eye(2)*(1-r.A**2-r.B**2)+mat.T@mat
            feat = r.moments(rec, 5)[j]
            rhs = feat*np.array([[r.A], [r.B]])
            np.testing.assert_allclose(x[j], np.linalg.solve(design, rhs), atol=1e-6)
    zero = r.Records(*(v[:0] for v in vars(tape.records).values()))
    np.testing.assert_array_equal(r.execute([("GBB", [[1, 1], [1, 1]])], zero, 5), 0)


def test_update_uses_selected_minus_predicted():
    y = r.axes("evidence", 4)
    records, _ = r.make("evidence", y, np.zeros_like(y))
    if len(records.owner) == 0:
        pytest.fail("empty fixture")
    # Code GEB uses inverse temperature five, scale one and per-site confidence.
    pooled = np.zeros_like(y)
    for i, j in enumerate(records.owner):
        b = r.H*y[j, 0]+r.G*records.sign[i]*y[j, 1]
        for k, winner in enumerate(records.path[i]):
            z = records.z[i].reshape(r.K, r.M, -1)[k]
            known = records.known[i].reshape(r.K, r.M)[k]
            q = r.t.soft(5*(r.COS*known+r.SIN*(z@b)))
            d = (z[winner]-q@z)*q[winner]
            pooled[j, 0] += d
            pooled[j, 1] += records.sign[i]*d
    np.testing.assert_allclose(r.comparisons("GEB", records, y), r.t.direction(pooled), atol=2e-5)
    with pytest.raises(ValueError):
        r.comparisons("GBQ", records, y)


def test_ridge_and_gate():
    rng = np.random.default_rng(474)
    s, d = rng.normal(size=(2, 4, 12, 2, 39))
    y = rng.normal(size=s.shape[1:])
    opt = f.fit(s, d, y)
    for k in range(2):
        x = np.stack([s[:, :, k].ravel(), d[:, :, k].ravel()], -1)
        a = np.vstack([x, np.sqrt(f.RIDGE*48)*np.eye(2)])
        b = np.r_[np.tile(y[:, k].ravel(), 4), np.sqrt(f.RIDGE*48), 0.]
        np.testing.assert_allclose(opt[k], np.linalg.lstsq(a, b, rcond=None)[0])
    assert r.apply(s, d, opt).shape == s.shape
    assert np.max(np.linalg.norm(r.apply(s, d, opt), axis=-1)) <= 1.000001


def test_forks_reset_only_teacher(monkeypatch):
    monkeypatch.setattr(f, "WORLDS", 2)
    trace = {"raw": [k+"|" for k in f.GRID]}
    program = [("EEA", [[1, .2], [1, .2]])]
    records = []
    prev = [{arm: {"program": program} for arm in f.ARMS},
            {arm: {"program": program*2} for arm in f.ARMS}]

    def collect(key, y, teacher):
        return teacher, 0

    def fit(current, train, jury, targets, menu):
        assert train == jury
        records.append((len(current), len(train)))
        return dict(program=current)

    monkeypatch.setattr(f, "data", collect)
    monkeypatch.setattr(f, "improve", fit)
    monkeypatch.setattr(f, "replay", lambda *args: (None, np.zeros((1, 2, 2, 39))))
    f.revision("strong", 2, trace, prev)
    assert records == [(2, 2), (2, 0), (2, 1), (2, 2), (0, 2), (2, 0), (2, 1)]

def test_reset_prediction_and_caps():
    from research.llm_rsi.phase3 import rebuild_reset as d
    y = r.axes("monitor", 3)
    w = d.scores(y)
    np.testing.assert_allclose(w[:, 0, 1:], r.t.SINE*y[:, 0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(w, axis=-1), 1., atol=1e-6)
    bad = y.copy()
    bad[:, 1] *= -1
    np.testing.assert_array_equal(w, d.scores(bad))
    assert d.caps("strong") == [147]*2+[146]*5
    assert d.caps("blind") == [229]*4+[228]*3
    np.testing.assert_array_equal(d.scores(np.zeros_like(y))[:, :, 0], 1.)
