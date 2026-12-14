from math import pi

import numpy as np
import pytest

pytest.importorskip("scipy")
from research.llm_rsi.phase3 import sieve_law as law, sieve_trial as study

s = study.s


def matrix(rho, precision, m, e, theta):
    v = np.array([np.cos(theta),np.sin(theta),0])
    out = np.zeros((3,3))
    for j,(mass,jj,delta) in enumerate(law.moments(rho,precision,m,e,theta)):
        cov = np.diag([1-j*rho,1.,1.])
        assert mass >= jj-1.e-10 and abs(mass-jj-delta)<1.e-10
        out += (precision if j else 1-precision)*(
            mass*cov - (mass-jj)*np.outer(cov@v,cov@v)/(v@cov@v))
    return out


def test_empirical_winners_are_not_an_unweighted_gaussian():
    rng = np.random.default_rng(7123)
    for rho,p,m,e,theta in [(.86,.65,4,0.,.68),(.7,.27,3,.17,1.2),(.9,1.,7,0.,.21)]:
        x = rng.normal(size=(100000,m,3))
        x[:,:,0] *= np.sqrt(1-rho*(rng.random((len(x),m))<p))
        best = np.abs(x[:,:,0]*np.cos(theta)+x[:,:,1]*np.sin(theta)).argmin(1)
        best[rng.random(len(x))<e] = 0
        win = x[np.arange(len(x)),best]
        np.testing.assert_allclose(win.T@win/len(win),matrix(rho,p,m,e,theta),atol=.014)


def test_full_replay_as_a_matrix_and_exact_rotation():
    angle,gap = 1.32,0.
    total = np.zeros((3,3))
    for m,p,e in [(4,.4,.1),(2,.9,0.),(5,1.,.5),(1,.8,1.),(99,.4,0.)]:
        args = (.87,p,m,e,angle)
        add = matrix(*args)
        total += add
        step = law.step(*args)
        assert abs(step-np.arccos(abs(np.linalg.eigh(add)[1][0,0]))) < 1.e-7
        prev = angle
        angle,gap = law.retain(*args,gap)
        val,vec = np.linalg.eigh(total[:2,:2])
        assert 0 < angle < prev
        assert abs(angle-np.arccos(abs(vec[0,0])))<1.e-10
        assert abs(gap-val[1]+val[0])<1.e-10


def test_orthogonal_switch_and_sixth_visit_predictions():
    for m,target in [(3,.7518),(16,.5294)]:
        angle = 1.2
        for _ in range(6):
            angle = law.step(.85,.95,m,0.,angle)
        assert abs(law.success(.85,angle)-target)<.0001
    assert law.step(.85,.95,3,0.,pi/2)==0.
    assert law.step(.85,.95,4,0.,pi/2)==pi/2
    with pytest.raises(ArithmeticError):
        law.step(2/pi,1.,2,0.,pi/2)
    assert law.step(.78,.1,2,1.,.7)==0.
    assert law.step(.78,.1,2,0.,0.)==0.


def test_sharp_asymptotics_and_nonmonotonicity():
    for p in [.01,.125,.5,1.]:
        for theta in [0.,.6,1.4]:
            a,b = law.terms(.96,p,100000,0.,theta)
            assert a/b*1.e10 == pytest.approx(law.ratio(.96,p,theta),rel=.0001)
    p = law.precision_peak(.96)
    assert p == pytest.approx(.125)
    assert law.exponent(.96,p,4) == pytest.approx(.872665,abs=1.e-6)
    assert law.exponent(.96,1.,4) == pytest.approx(.188496,abs=1.e-6)
    assert law.precision_peak(.4)==1.


def test_sieve_policy_and_sql():
    role = np.repeat(np.arange(3),3)
    a = np.array([0,4,6])
    b = np.array([[2,1,4],[6,7,3],[5,8,0]])
    s.sql_check(role,a,b[:,0])
    x = np.eye(3)[role]
    mask = np.array([[1,1,1],[1,1,0],[1,1,1]],bool)
    refresh = np.array([True,False,False])
    assert study.choose("easy",x,np.eye(3),a,b,mask,refresh).tolist()==[2,6,8]
    assert study.choose("hard",x,np.eye(3),a,b,mask,refresh).tolist()==[4,6,5]
    with pytest.raises(ValueError):
        s.collide(role,a,a)
    p = s.train(x,a,b[:,0])
    assert np.linalg.norm(p)==pytest.approx(np.sqrt(3))
    np.testing.assert_allclose(p,p.T,atol=1.e-12)


def test_source_labels_do_not_overlap():
    src,_ = s.exercise(range(4),112)
    reset,_ = s.exercise([5,6],113)
    dev,_ = s.exercise([4],114)
    deploy,_ = s.exercise([7],115)
    assert len(set(np.concatenate([src,reset,dev,deploy]))) == 6144
