"""Every promoted cut excludes no complete integer solution, including non-planted covers."""
from itertools import combinations
import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import blocker as b, blocker_screen as s, crew


def test_joint_is_not_individual():
    # The two endpoint edges strand the central jobs when taken together.
    edges = [(0,1),(2,3),(0,4),(1,5),(2,4),(3,5)]
    x = np.zeros((6,6),bool)
    x[np.arange(6)[:,None], edges] = True
    assert b.blocks(x,4,[0,1]) and not b.blocks(x,4,[0]) and not b.blocks(x,4,[1])
    assert x[[0,4,5]].any(0).all() and x[[1,2,3]].any(0).all()
    assert not b.blocks(x,4,[0,-1]) and not b.blocks(x,4,[0,4])
    assert not b.blocks(x,4,[0,0])
    with pytest.raises(ValueError):
        list(b.unpack(x,np.array([[0,0,4]])))


def test_cuts_match_exhaustive_and_trace_preserves_trajectories():
    rng = np.random.default_rng(177)
    count = 0
    for k in range(64):
        x = np.zeros((11,12),bool)
        x[np.arange(4)[:,None],np.arange(12).reshape(4,3)]=True
        for row in x[4:]:
            row[rng.choice(12,3,replace=False)]=True
        valid=[set(y) for y in combinations(range(11),4) if x[list(y)].any(0).all()]
        prior=rng.normal(size=len(x))
        runs = crew.attempt(x,[k],k%5,6,prior)
        out, cost, log = crew.attempt(x,[k],k%5,6,prior,record=True)
        assert all(np.array_equal(a,c) for a,c in zip(runs,(out,cost),strict=True))
        assert len(log)==cost[0,1]
        for prefix,job,clause in b.unpack(x,log):
            for cut in (clause,b.core(x,job,list(prefix),True)):
                assert b.blocks(x,job,cut)
                assert all(not b.blocks(x,job,list(set(cut)-{i})) for i in cut)
                assert all(not set(cut)<=v for v in valid)
            count+=1
    assert count>0
    with pytest.raises(ValueError):
        crew.attempt(x,[0,1],4,record=True)


def test_regression_and_rotations():
    x = np.array([[-1,0],[1,0],[-1,0],[1,0]])
    assert np.allclose(s.regress(x,np.array([0,2,0,2]),x),1+x[:,0]/1.1)
    obs = [s.calibrate((k,(5,3,5),(.8,2,.3,False))) for k in range(8)]
    choices = s.freeze(obs[:4],obs[4:],np.array([[2,0],[0,1],[0,1],[1,1]]))
    assert np.array_equal(np.roll(choices["proof"],1),choices["proof_rotate"])
    assert choices["fixed"] == [0]*4


def test_frozen_action_counts():
    d = json.loads((s.HERE/"blocks-7402.json").read_bytes())
    # Freeze hashed integer keys in ascending order. JSON keys 10 and 18 keep this order.
    assert s.digest(d["frozen"]) == d["lock"]
    scores = np.array(d["outcomes"]).sum(1)
    assert scores.shape == (320,2)
    assert np.all((scores>=0) & (scores<=8))
    for k, panel in d["results"].items():
        misses = np.asarray(panel["solved"]) == 0
        assert sum(panel["solved"]) == panel["work"][0]
        assert panel["certified"] == len(misses)*4-sum(panel["solved"])
        for group, mask in (("all", np.ones_like(misses)), ("none",misses)):
            info = panel["scores"][group]
            assert info["denominator"] == mask.sum()*8
            assert info["retrospect"] == scores[mask].max(1).sum()
            for action, choices in d["frozen"][k]["choices"].items():
                assert scores[np.arange(320), choices][mask].sum() == info["totals"][action]
