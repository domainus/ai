import numpy as np

from research.llm_rsi.phase3 import scale as z


def test_recover_parabolic_response_on_grid():
    levels = z.GRID[z.LOOK]
    points = z.GRID[:,None,None]
    raw = 5-(points-levels)**2
    assert np.array_equal(z.three(raw)["quadratic"],np.arange(8))
    shuffled = raw+np.random.default_rng(91).normal(size=(8,15,1))
    np.testing.assert_array_equal(z.three(shuffled)["quadratic"],np.arange(8))
    assert np.all(z.three(np.zeros((2,1,3)))["best3"]==0)


def test_scores_round_trip_and_controls():
    rng = np.random.default_rng(30)
    data = {name:rng.normal(size=(z.WORLDS,16,8)) for name in ("scout","jury")}
    data.update(strong=data["scout"].mean(1),cos=data["jury"].mean(1))
    record = z.decode(z.encode(data))
    for k in data:
        assert np.max(abs(data[k]-record[k]))<.000051
    out = z.summary(record)
    assert out["best"]["strong"]>=out["line"]["strong"]>=out["unit"]["strong"]
    assert out["line"]["strong"]==out["constant"]["strong"]
    assert abs(out["unit"]["strong"]-data["strong"][:,3].mean())<1e-12
