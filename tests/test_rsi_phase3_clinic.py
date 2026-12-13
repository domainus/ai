import json
from itertools import combinations, product
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import clinic as c
from research.llm_rsi.phase3.clinic_step import Calibration, CORRECT, COOL, SOFT, UNIFORM
from research.llm_rsi.phase3.domain import HERE


def test_graph_generator_and_independent_judge():
    truth = c.labs(331,3,7)
    g = c.generate("graph",truth,2,4,3)
    assert np.array_equal(g.links, g.links.swapaxes(-1,-2))
    answers = np.einsum("nlkvd,nd->nlkv",g.fields,truth).argmax(-1)
    assert c.verify(g,answers[:,:,None,:]).all()
    all_picks = np.array(list(product(range(3),repeat=4)))
    trials = np.tile(all_picks[None,None], (3,2,1,1))
    verdict = c.verify(g,trials)
    for i, j, k in np.ndindex(verdict.shape):
        ids = [a*3+v for a,v in enumerate(all_picks[k])]
        assert verdict[i,j,k]==all(g.links[i,j,x,y] for x,y in combinations(ids,2))
    for bad in (trials==1, trials*1.0, trials-1, trials+1, trials[:,:,:,:3]):
        with pytest.raises(ValueError):
            c.verify(g,bad)


def test_alignment_update_from_raw_link_sums():
    rng = np.random.default_rng(600)
    b = c.generate(900,c.labs(3,3,5),2,5,6)
    cal = Calibration(b)
    w = rng.standard_normal((3,5),dtype=np.float32)
    for r in (UNIFORM, SOFT, CORRECT, COOL[-1]):
        predicted = cal.step(w,r)
        for i in range(3):
            out = np.zeros(5)
            for f,a in zip(b.fields[i],b.links[i],strict=True):
                z = f.astype(float)@w[i]
                q = np.exp(z*r.focus)
                q /= q.sum(-1)[:,None]
                votes = np.array([sum(q.flat[j] for j in np.where(x)[0])
                                  for x in a]).reshape(5,6)
                votes -= votes.mean(-1)[:,None]
                target = np.exp(r.prior*z+r.evidence*votes/votes.std())
                target /= target.sum(-1)[:,None]
                out += (f*(target-r.subtract*q-(1-r.subtract)/6)[...,None]).sum((0,1))
            out += (2*5)*w[i]*r.retain
            assert np.allclose(predicted[i],out/np.linalg.norm(out),atol=3e-6)


def test_gap_and_cost_counters():
    u = c.labs(32,8,6)
    boards = c.generate(333,u,2,7,8)
    # Following each site's best constrained option preserves a feasible clique.
    assert (c.solve(boards,u,100,noise=0)==16).all()
    w = Calibration(boards).apply(COOL)
    assert np.array_equal(c.solve(boards,w,2),c.solve(boards,w,2))
    for method in ("rank","pairs","product"):
        assert c.solve(boards,w,2,method,starts=3).shape==(8,2)


def test_raw_recount():
    data = json.loads((HERE/"clinic-8001.json").read_bytes())
    for row in data["results"].values():
        counts = np.array(row["counts"])
        assert counts.shape==(6,96)
        assert row["hits"]==int(counts.sum())
        assert row["total"]==16*counts.size
        for j,b in enumerate((1,4,16)):
            wins = sum(comb(16,b)-comb(16-int(x),b) for x in counts.flat)
            assert row["pooled"][j]==pytest.approx(wins/(comb(16,b)*counts.size))
