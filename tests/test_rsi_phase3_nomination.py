from fractions import Fraction as Q
from itertools import product
from math import log

import numpy as np

from research.llm_rsi.phase3 import nomination as law


def brute(m,n,p,h,d,nominate):
    total = 0
    for js in product((0,1),repeat=n):
        given = h**sum(js)*(1-h)**(n-sum(js))
        for b in product((0,1),repeat=m*n*d):
            raw = np.array(b).reshape(m,n,d)
            raw[0,range(n),1-np.array(js)]=1
            score = raw[:,:,0].sum(1) if nominate else raw.sum((1,2))
            if score[0]==max(score):
                mass = p**sum(b)*(1-p)**(len(b)-sum(b))
                total += given*mass/int((score==score[0]).sum())
    return total


def test_independent_enumeration():
    p,h = Q(2,5),Q(3,4)
    assert brute(2,2,p,h,2,False)==law.census(2,2,p,2)
    assert brute(2,2,p,h,2,True)==law.rate(law.panel(2,2,p),h)
    assert law.rate(law.panel(4,3,p),Q(0))==Q(1,4)


def test_channel_and_endpoint_bound():
    for d,p in ((2,.16),(4,.5),(7,.75)):
        for h in (1/d,.72,1.):
            q = [h]+[(1-h)/(d-1)]*(d-1)
            values = []
            for r in range(1,d+1):
                info = 0.
                for bits in product((0,1),repeat=r):
                    base = p**sum(bits)*(1-p)**(r-sum(bits))
                    alt = sum(q[j]*(base if j>=r else bits[j]*base/p) for j in range(d))
                    if alt>0:
                        info += alt*log(alt/base)
                assert abs(info-law.information(d,h,p,r))<1e-13
                values.append(info)
            assert (np.diff(values,2)>-1e-13).all()
            for c in (0.,.5,10.,230.):
                rates = np.array(values)/(c+np.arange(1,d+1))
                assert max(rates)<=max(rates[0],rates[-1])+1e-13


def test_finite_interval_and_setup_switch():
    from research.llm_rsi.phase3 import nomination_bounds
    nomination_bounds.check()
    row = law.panel()
    all_links = law.census()
    assert law.rate(row,.235)<all_links
    assert law.rate([v**4 for v in row],.235)>all_links**4
    cuts = law.transitions()
    assert cuts["whole"][1]<cuts["single"][0]
    assert all(np.diff([v[0] for v in cuts["information"].values()])>0)

def test_raw_link_alignment_and_eligibility():
    from research.llm_rsi.phase3 import nomination_trial as study

    rng = np.random.default_rng(221)
    u = rng.normal(size=(4,40))
    graph,t,word,nominees = study.table(rng,np.concatenate((u[:1],u)),3)
    np.testing.assert_array_equal(t,nominees[:,:,0])
    for i,j in np.ndindex(word.shape):
        block = graph[i,j,word[i,j]]
        assert block[np.arange(law.N),t[i]].all()
    ties = rng.random((3,law.K,law.M))
    answer = study.classify(graph,nominees,[1.,.5,.6,.3],ties)
    assert answer.shape==(3,law.K,14)
    for r,k in np.ndindex(3,law.K):
        for arm in range(4):
            indices = nominees[r,:,arm]
            a = graph[r,k,:,np.arange(law.N),indices]
            best = np.argmax(a.sum(0)+ties[r,k])
            assert answer[r,k,2+3*arm]==best
    np.testing.assert_array_equal(answer[:,:,2],answer[:,:,4])


def test_no_teacher_expanded_pool():
    v = law.top(law.M,law.D*law.N,law.P)
    w = law.binomial(law.D*law.N,law.P+(1-law.P)/law.D)
    strength = np.dot(v,w)
    assert .30065638<strength<.30065639 and strength>law.census()

def test_forecast_on_independent_raw_panels():
    from hashlib import sha256
    import json
    from research.llm_rsi.phase3 import nomination_trial as r

    locked = r.f.OUT.read_bytes()
    f,d = json.loads(locked),json.loads(r.OUT.read_bytes())
    assert sha256(locked).hexdigest()==d["forecast"]
    assert sha256(r.f.f.OUT.read_bytes()).hexdigest()==f["fit"]
    counts = np.array(d["solved"])
    assert counts.shape==(128,20,5) and (counts.sum(-1)==128).all()
    table = counts.sum(0)
    totals = {k:np.array([v@np.arange(5)/4,v[-1]])/16384
              for k,v in zip(d["labels"],table,strict=True)}
    for k,value in totals.items():
        np.testing.assert_allclose(value,d["summary"][k])
    a = law.census()
    differences = list(totals["census"]-[a,a**4])
    expected = np.mean(f["predictions"],0)
    rates = np.sum(d["exposures"],0)/(16384*48)
    for k,p,h in zip(r.f.NAMES,expected,rates,strict=True):
        differences.extend([h,*totals[k+".nominee"]]-p[:3])
    assert np.isclose(max(abs(np.asarray(differences))),d["max_error"])
    assert d["in_band"] and d["max_error"]<=f["radius"]
    assert (totals["source.nominee"]<totals["census"]).all()
    for other in ("census","G1.nominee"):
        assert (totals["G6.nominee"]>totals[other]).all()
