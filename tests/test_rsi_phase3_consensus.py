from itertools import product
from math import log

import numpy as np
import pytest

from research.llm_rsi.phase3 import consensus as c, nomination


def enumerate_panel(n,k,m,p):
    size = n*k*m
    raw = np.array(list(product((False,True),repeat=size))).reshape(-1,k,m,n)
    base = p**raw.sum((1,2,3))*(1-p)**(~raw).sum((1,2,3))
    exact = []
    for j in range(n+1):
        a = raw.copy()
        a[:,:,0,:j] = True
        best = c.block_counts(a).reshape(len(raw),-1)
        top = best==best.max(axis=1,keepdims=True)
        exact.append(base@(top[:,0]/top.sum(1)))
    return np.array(exact)


def test_bounds_against_all_arrays():
    for n,k,m in ((3,2,2),(2,3,2),(2,2,3),(3,1,3)):
        for p in (.21,.55,.77):
            lower,upper = c.bounds(n,k,p,m).T
            actual = enumerate_panel(n,k,m,p)
            assert np.all((lower<=actual+1e-13)&(actual<=upper+1e-13))
            assert abs(actual[0]-m**(-k))<1e-13
            assert abs(actual[-1]-((1-(1-p**n)**m)/(m*p**n))**k)<1e-13
            if k==1:
                independent = [sum(v*w for v,w in zip(c.true_counts(n,k,p,j),
                    nomination.top(m,n,p),strict=True)) for j in range(n+1)]
                np.testing.assert_allclose(actual,independent,atol=1e-13)


def test_likelihood_and_marginals():
    p,h = .56,.44
    a = np.random.default_rng(5).random((5,3,2,4))<p
    count = c.block_counts(a)
    marg = c.marginal(count,np.log1p(h/((1-h)*p**3)))
    for row,b in enumerate(a):
        weights = np.zeros((3,2))
        for w in product(range(2),repeat=3):
            incident = b[np.arange(3),list(w)]
            assert int(count[(row,*w)])==int(incident.all(axis=0).sum())
            prob = 0.
            for good in product((False,True),repeat=4):
                prior = h**sum(good)*(1-h)**(4-sum(good))
                if incident[:,list(good)].all():
                    ones = b.sum()-3*sum(good)
                    prob += prior*p**ones*(1-p)**(~b).sum()
            weights[np.arange(3),list(w)] += prob
        np.testing.assert_allclose(marg[row],weights/weights.sum(axis=1,keepdims=True))
    a = np.zeros((1,3,2,64),bool)
    a[0,np.arange(3),[1,0,1],63] = True
    assert c.marginal(c.block_counts(a),None).argmax(-1).tolist()==[[1,0,1]]
    with pytest.raises(ValueError):
        c.block_counts(np.zeros((1,2,3,65),bool))


def test_information_chain():
    for h in (.02,.3,.8,.94):
        for p in (.4,.71,.85):
            d = []
            for k in range(1,9):
                vals = []
                for bits in product((0,1),repeat=k):
                    base = p**sum(bits)*(1-p)**(k-sum(bits))
                    prob = (1-h)*base+h*all(bits)
                    vals.append((prob,log(prob/base)))
                mean = sum(a*b for a,b in vals)
                var = sum(a*(b-mean)**2 for a,b in vals)
                np.testing.assert_allclose(c.information(k,h,p),(mean,var),atol=1e-13)
                for ell,value in enumerate(d,1):
                    rate = h+(1-h)*p**ell
                    gain = rate*c.information(k-ell,h/rate,p)[0]
                    assert abs(mean-value-gain)<1e-12
                d.append(mean)
            assert np.all(np.diff([0]+d,2)>0)


def test_cavity_exact_for_one_factor():
    from research.llm_rsi.phase3 import cavity
    rng = np.random.default_rng(6)
    for k in range(1,6):
        z = rng.random((7,k,3,1))<.65
        a = cavity.propagate(z,.6,.65)
        b = c.marginal(c.block_counts(z),np.log1p(1.5/.65**k))
        np.testing.assert_allclose(a,b)
        y = rng.random((7,k,1,5))
        reference = np.stack([np.delete(y,i,axis=1).prod(1) for i in range(k)],1)
        np.testing.assert_allclose(cavity.excluded_product(y),reference)


def test_locked_joint_prediction():
    from research.llm_rsi.phase3 import consensus_forecast as f
    import json
    a = json.loads(f.OUT.read_bytes())
    n = np.array(a["histogram"])
    lo,hi = c.bounds().T
    separate = np.asarray(nomination.panel())**c.K
    assert np.all(lo<=hi) and np.all(hi>separate-1e-12)
    for label,b in zip(f.f.NAMES,n,strict=True):
        assert b.sum()==f.f.WORLDS*f.f.QUERIES*f.f.REPS
        x = np.array([np.maximum(lo,separate),hi,separate])@b/b.sum()
        np.testing.assert_allclose(a["ideal_bounds"][label],x,rtol=0.,atol=7.e-11)


def test_high_multiplicity_and_recount():
    import json
    from hashlib import sha256
    from research.llm_rsi.phase3 import consensus_trial as t

    # At j=n every survivor ties. Even a small chance of surviving matters.
    low,high = c.bounds(48,8,.7,256)[-1]
    power = -np.expm1(256*np.log1p(-.7**48))/(256*.7**48)
    assert .99996<low<power**8<high<1.
    trial = json.loads(t.OUT.read_bytes())
    blob = t.a.OUT.read_bytes()
    assert trial["forecast"]==sha256(blob).hexdigest()
    lock = json.loads(blob)
    hits = np.array(trial["solved"])
    assert hits.shape==(128,6,3,5) and np.all(hits.sum(-1)==128)
    r = hits[:,:,:,-1].sum(0)/16384
    assert np.array_equal(r,trial["rates"])
    for teacher,(solo,joint,extra) in zip(trial["names"],r,strict=True):
        a,b,z = lock["ideal_bounds"][teacher]
        assert max(abs(solo-z),a-joint,joint-b)<=lock["radius"]
        if teacher in ("G3","G6","First6"):
            assert joint-solo>.12 and extra-solo>.08
