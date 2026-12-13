"""Unordered pairing, teacher intervention and compositional transfer."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from research.llm_rsi.phase3 import link_model as lm, link_teacher as lt, link_trial as trial

SCRIPTS = ("GV-2|", "PM+3|", "UE+2|", "UL-1|")


@pytest.fixture(autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def test_scramble_sufficient_statistics_and_equivariance():
    w = lm.initial()
    m, (u, d) = lm.synthetic(5, 1., 3)
    assert not torch.allclose(d, torch.eye(lm.N, dtype=d.dtype))
    assert torch.allclose(d@m.y, m.x@u.mT)
    assert torch.allclose(m.estimate(d), u)
    a, b = u[0], u[1]
    x, y = np.random.default_rng(32).permutation(lm.N), np.arange(lm.N)[::-1].copy()
    changed = lm.Matcher(m.x[:, x]@a.mT, m.y[:, y]@b.mT)
    p, q = m.run(w), changed.run(w)
    assert torch.allclose(q, p[:, x][:, :, y])
    assert torch.allclose(changed.estimate(q), b@m.estimate(p)@a.mT)
    e = lt.search(m, w, SCRIPTS)
    z = lt.search(changed, w, SCRIPTS)
    assert torch.allclose(e.quality, z.quality)
    assert torch.equal(e.choose()[0][:, x][:, :, y], z.choose()[0])


def test_counterfactual_rows_and_assignment():
    m, truth = lm.synthetic(875, .84, 3)
    m.x[0, 0] = 0
    m = lm.Matcher(m.x, m.y)
    anchor = torch.zeros((3, lm.N, lm.N), dtype=m.x.dtype)
    anchor[:, 4, 7] = 1
    p = m.run(lm.initial(), anchor)
    assert torch.equal(p[:, 4], anchor[:, 4])
    assert torch.equal(p[:, :, 7], anchor[:, :, 7])
    assert torch.allclose(p.sum(2), torch.ones_like(p[:, :, 0]))
    e = lt.search(m, lm.initial(), SCRIPTS)
    assert all(len(set(row)) == 4 for row in e.anchors.tolist())
    d, _, pick = e.choose()
    assert (d.sum(1) == 1).all() and (d.sum(2) == 1).all()
    assert torch.equal(e.quality.argmax(1), pick)
    _, _, pick = e.choose(truth[0])
    assert torch.equal(lt.alignment(e.rotations, truth[0][:, None]).argmax(1), pick)
    with pytest.raises(ValueError):
        lt.program({"raw":["AV-2|"]*4})


def test_frozen_teacher_reset_and_invisible_grader(monkeypatch):
    monkeypatch.setattr(lt, "BATCHES", 1)
    monkeypatch.setattr(lt, "BATCH", 2)
    traces = [{"raw":SCRIPTS}]*7
    params = []
    for replay in range(2):
        if replay:
            def wrong(k, r, n):
                data, (u, d) = lm.synthetic(k, r, n)
                return data, (-u, d.roll(1, dims=2))
            monkeypatch.setattr(lt, "synthetic", wrong)
            monkeypatch.setattr(trial.school, "synthetic", wrong)
        result, bank = trial.school.lock(75, traces)
        path = result["paths"]
        for i, row in enumerate(result["history"]):
            for arm, j in (("first", min(i, 1)), ("static", 0), ("self", i)):
                label = "blind/"+arm
                assert row["contest"][label]["actor"] == path[label][j]
        params.append({k:v for k, v in result["labels"].items() if "/blind/" in k})
        tags = result["labels"]
        # Every teacher giving the same reset targets must create the same child.
        children = {}
        for label, cell in result["reset"][0].items():
            child = tags["rebuild/"+label]
            assert children.setdefault(cell["labels"], child) == child == lt.name(bank[child])
    assert params[0] == params[1]


def test_product_order_and_exact_contraction():
    u = np.stack([trial.a.rotation(i, lm.D) for i in range(3)])
    v = trial.compose(u)
    assert np.allclose(v[-1], u[2]@u[1]@u[0])
    # Independent flips ±1 on the entire map with masses .75, .25.
    value = 0.
    for signs in np.ndindex(2, 2, 2):
        prod = trial.compose(u*(1-2*np.array(signs))[:, None, None])
        weight = .25**sum(signs)*.75**(3-sum(signs))
        value += weight * (v[-1]*prod[-1]).sum()/lm.D
    assert value == pytest.approx(.5**3)
