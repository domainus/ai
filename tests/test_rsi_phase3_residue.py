import numpy as np
import pytest

from research.llm_rsi.phase3 import residue as r, residue_trial as t, suffix as p, xor as x


def test_mixed_path_survives_each_interior_deletion():
    a, path = x.tight(9277, 7, 25, 36, True)
    word = r.rows_only(7, path)
    assert all(x.program(7, row) == x.program(7, line) for row,line in zip(word, path))
    i, j = np.nonzero(r.d.frontier(7, word) >= 0)
    ix = r.d.frontier(7, word)[i,j]
    assert ((j>=14) & (ix>0) & (ix<24)).any()
    child = a[i]
    x.step(child, j)
    new = r.trim(word[i], ix)
    assert all(x.check(m, 24, x.program(7, w)) for m,w in zip(child,new))
    with pytest.raises(ValueError):
        r.trim(word, np.full(36,-1))


def test_teachers_change_verified_tasks_under_equal_sample_budget():
    key = 9278
    arms = [p.Agent(z) for z in (p.demo(), -p.demo())]
    samples = [r.draw(key,7,25,96,8,z) for z in arms]
    assert np.any(samples[0][0] != samples[1][0])
    for a, word in samples:
        f, y, report = t.lessons(key, a, word)
        assert f.shape == (768, 32)
        assert report["labels"] == len(y) == 768
        assert report["queries"] < report["unique"] < 768
        # Independent truth on every drop, including the already certified ones.
        _, status, features = x.inspect(a, True)
        u,v = np.nonzero(status==1)
        live, _ = t.bench.truth(a, 17, u, v, "truth")
        rng = np.random.default_rng(t.seed(key, "sample"))
        ix = np.hstack([rng.choice(np.flatnonzero(u == b), size=8) for b in range(len(a))])
        np.testing.assert_array_equal(f, features[u[ix],v[ix]])
        np.testing.assert_array_equal(y, live[ix])


def test_single_early_jump_does_not_pass():
    cell = dict(stars={"12":54}, mean=[.5,.7,.9], cells=[dict(replay_gap=0)])
    arms = {k:cell for k in ("g0","sharp","fixed6","uniform","double","first","lag")}
    for i in range(1,7):
        arms[f"g{i}"] = dict(cell, mean=[.58,.79,.95], stars={"12":60})
    result = t.screen(arms)
    assert result["records"] == [1] and result["checks"]["margin"] and not result["passed"]
