from hashlib import sha256
import json
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import frame as f, frame_law as law, frame_trial as trial, network as net


def test_projection_against_two_indistinguishable_worlds():
    rng = np.random.default_rng(188)
    d = 12
    q = f.world(rng,d)
    assert np.allclose(q@q.T,np.eye(d))
    assert np.allclose(q+q.T,2*f.RHO*np.eye(d))
    x = f.unit(rng.standard_normal((12,d)))
    u = f.unit(rng.standard_normal((100,d)))
    pair = f.Paired(d)
    for r in range(7):
        pair.fit(x[:r],x[:r]@q)
        assert pair.pairs==r
        mean = f.RHO*np.eye(d)+f.SINE*pair.turn
        rival = 2*mean-q
        assert np.allclose(rival.T@rival,np.eye(d))
        assert np.allclose(x[:r]@rival,x[:r]@q)
        y = pair.predict(u)
        radius = np.linalg.norm(u@mean,axis=1)
        for w in (q,rival):
            assert np.allclose((y*(u@w)).sum(1),radius)
        prediction = f.unit(rng.standard_normal(u.shape))
        worst = np.minimum(*[(prediction*(u@w)).sum(1) for w in (q,rival)])
        assert (worst<=radius+1e-10).all()
    with pytest.raises(ValueError):
        pair.fit(x,-x@q)


def test_cutoffs_monotone_on_same_board_and_order_ties():
    rng = np.random.default_rng(1)
    n,k,m = 120,9,13
    a,b = rng.standard_normal((2,n,k,m))
    truth = a.argmax(-1)
    board = net.draw(rng,truth,m,np.linspace(.36,.94,n))
    aligned = []
    for x in np.linspace(-1,1,41):
        y,_ = f.search(board,x*a+np.sqrt(1-x*x)*b,36)
        aligned.append((y==truth).all(-1))
    assert np.all(np.diff(np.array(aligned,int),axis=0)>=0)
    assert all(aligned[-1]) and not any(aligned[0])
    high = f.cutoffs((board,truth,a,b),bits=5)
    for i in range(33):
        x = i/32
        y,_ = f.search(board,x*a+np.sqrt(1-x*x)*b)
        assert np.array_equal(high<=i,(y==truth).all(-1))
    # If scores tie, use the first option.
    full = net.draw(rng,truth,m,1.)
    y,c = f.search(full,0*a)
    assert (y==0).all() and (c==k).all()


def test_beta_tail_and_frozen_terminal_law():
    z = np.array([0,.125,.5,.95,1])
    cosines = np.sqrt(f.RHO**2+z*f.SINE**2)
    assert np.allclose(law.admission(cosines,6),
                       [.2,((1-z)**2).mean(),(1-z**2).mean(),1])
    p = law.admission(cosines)
    assert np.allclose(law.transition(p,9).sum(1),1)
    actual = law.evolve(p,9,5,False)[-1]["law"]
    expected = np.zeros_like(actual)
    for i in range(46):
        expected[min(i,32)] += comb(45,i)*.2**i*.8**(45-i)
    assert np.allclose(actual,expected)
    live = law.evolve(p,9,5)[-1]["law"]
    assert (np.cumsum(live)<=np.cumsum(actual)+1e-12).all()


def test_recompute_forecast_and_tiny_full_dimension_trial():
    data = json.loads(law.OUTPUT.read_bytes())
    histogram = data["bins"]
    assert sum(histogram)==law.CAL
    for name,row in law.forecast(np.repeat(np.arange(len(histogram)),histogram)).items():
        assert np.allclose(row["p"],data[name]["p"])
        for mode in ("live","static"):
            for a,b in zip(row[mode],data[name][mode],strict=True):
                assert np.allclose(a["law"],b["law"])
    sample = trial.episode("toy",size=7,waves=2)
    assert sample[0]["live"]==sample[0]["static"]
    assert sample[1]["live"]==sample[1]["static"]
    assert sample[1]["live"]["planes"]==sample[0]["initial"]["exact"]


def test_frame_receipts_are_prior_to_updates():
    d = json.loads(trial.OUTPUT.read_bytes())
    assert d["sha256"]==sha256(law.OUTPUT.read_bytes()).hexdigest()
    assert len(d["rows"])==trial.WORLDS
    for history in d["rows"]:
        assert len(history)==law.WAVES+1
        for t,row in enumerate(history):
            for v in row.values():
                assert 0<=v["exact"]<=v["reported"]<=law.COUNT
                assert f.SITES*law.COUNT<=v["branches"]<=f.CAP*law.COUNT
            for arm,source in (("live","live"),("static","initial")):
                assert row[arm]["planes"]==min(f.D//2,sum(
                    old[source]["exact"] for old in history[:t]))
        assert history[0]["live"]==history[0]["static"]
        assert history[1]["live"]==history[1]["static"]
    recounted = trial.assess(d["rows"],json.loads(law.OUTPUT.read_bytes()))
    assert recounted["held"] and all(d[k]==v for k,v in recounted.items())
