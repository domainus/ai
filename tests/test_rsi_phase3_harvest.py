"""Public 37D checks, including adversarial error coupling on a fixed grouping."""

import itertools
from math import comb

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.optimize import linprog
from research.llm_rsi.phase3 import harvest_plan as dp


def credit(p, eps, robust):
    j = max(0, 1-sum(1-p)) if robust else np.prod(p)
    return len(p)*(1-2*eps)*j + eps*(sum(p)-2*sum(1-p))


def brute(p, eps, robust, r, cap):
    if not r:
        return 0.
    scores = []
    for size in range(1, min(cap, len(p)-r+1)+1):
        for block in itertools.combinations(range(len(p)), size):
            val = credit(p[list(block)], eps, robust)
            scores.append(val + brute(np.delete(p, block), eps, robust, r-1, cap))
    return max(scores)


@pytest.mark.parametrize("robust", [False, True])
def test_sorted_suffix_beats_all_variable_disjoint_groupings(robust):
    rng = np.random.default_rng(137)
    for p in (rng.random(6), np.array([.8,.7,.25,1.,.8,0]), np.zeros(6), np.ones(6)):
        for eps in (0., .04, .46):
            for r in (1,2,3):
                rows, sizes, value = dp.plan(p, r, eps, 3, robust=robust)
                assert len(set(rows)) == len(rows) == sum(sizes)
                assert len(sizes) == r and min(sizes) >= 1 and max(sizes) <= 3
                assert value == pytest.approx(brute(p, eps, robust, r, 3))
                assert value == pytest.approx(sum(credit(p[b],eps,robust)
                    for b in np.split(rows,sizes.cumsum()[:-1])))


def test_worst_joint_and_private_random_groups():
    worlds = np.array(list(itertools.product([0.,1.],repeat=6)))
    def worst(p, reward):
        result = linprog(reward,A_eq=np.column_stack([worlds,np.ones(len(worlds))]).T,
                         b_eq=np.r_[p,1.],bounds=(0,None))
        assert result.success
        return result.fun
    p = np.array([.96,.7,.35,.81,.82,.8])
    eps = .04
    rows, sizes, value = dp.plan(p, 2, eps, 4, robust=True)
    assert value == pytest.approx(worst(p,[sum(credit(x[b],eps,False)
        for b in np.split(rows,sizes.cumsum()[:-1])) for x in worlds]))
    for mu in (.22,.5,.73,.9):
        k = int(6*mu)
        for m in range(1,5):
            gain = [dp.intact(6,r,m) for r in (k,k+1)]
            interp = gain[0]+(6*mu-k)*(gain[1]-gain[0])
            reward = [sum(m*all(x[list(g)]) for g in itertools.combinations(range(6),m))/comb(6,m)
                      for x in worlds]
            assert interp == pytest.approx(worst(np.full(6,mu),reward))


def test_integer_switch_and_bad_costs():
    for n in range(1,80):
        for right in range(n+1):
            cap = min(10,n)
            assert dp.best(n,right,cap) == max(range(1,cap+1),
                            key=lambda m:dp.intact(n,right,m))
    with pytest.raises(ValueError):
        dp.plan([.5]*5,6,.04)
    with pytest.raises(ValueError):
        dp.plan([.5]*4,2,.5)


def test_mixed_width_gradient_and_actual_sql_bits():
    from research.llm_rsi.phase3 import harvest_teach as h
    from scipy.optimize import check_grad
    rng = np.random.default_rng(1)
    width = np.tile([4,2,3,1],32)
    x = rng.normal(size=(width.sum(),5))
    w = rng.normal(size=5)
    labels = rng.integers(16,size=len(x))
    y = (labels + (rng.random(len(x))<.3)) % 16
    coins = rng.random((len(x),4))
    replies = np.stack([h.t.h.task.sqlite_check(i,np.eye(16,dtype=bool)) for i in range(16)])
    cases = replies[y,labels]
    good = np.array([all(b) for b in np.split(cases,width.cumsum()[:-1])])
    for eps in (0., .04):
        bits = h.ask((None,None,y,coins),np.arange(len(x)),labels,width,eps)
        assert np.array_equal(bits, good ^ (coins[:128,0]<eps))
        def loss(q):
            return h.objective(q,x,width,bits,eps)
        assert check_grad(lambda q:loss(q)[0],lambda q:loss(q)[1],w)<2.e-4


def test_verifier_fork_has_no_label_or_solver_channel():
    from research.llm_rsi.phase3 import harvest_teach as h
    r = np.random.default_rng(13)
    z = r.normal(size=(72,128)).astype(np.float32)
    z /= np.linalg.norm(z,axis=1,keepdims=True)
    basis = h.t.rule.Basis(z@z.T,z)
    ref = r.integers(0,72,(1024,16))
    x = r.integers(0,72,1024)
    w = h.t.initial()
    offer = h.propose(basis,w,ref,x)
    y = (offer.label + (r.random(1024)<.32))%16
    coins = r.random((1024,4))
    panel = ref,x,y,coins
    def trial(p):
        return h.collect(basis,p,offer,None,"live",.04)
    lesson, observed, trace = trial(panel)
    changed = y.copy()
    changed[~np.isin(np.arange(len(x)),trace["ids"])] = 7
    lesson2, _, repeat = trial((ref,x,changed,coins))
    assert repeat == trace and np.array_equal(lesson[1],lesson2[1])
    v = h.fit([observed],.04)
    fork = h.collect(basis,panel,offer,v,"live",.04)[2]
    assert fork["slate"] == trace["slate"] and fork["ids"] != trace["ids"]
    assert np.array_equal(w,h.t.initial())
    assert len(set(trace["ids"])) == sum(trace["sizes"]) <= 512
    assert np.array_equal(offer.label[trace["ids"]],trace["proposals"])
