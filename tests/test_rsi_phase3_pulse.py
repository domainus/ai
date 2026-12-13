from math import isclose

import numpy as np
import pytest

from research.llm_rsi.phase3 import pulse as p, pulse_check as check


def test_pulses_with_retention():
    m=check.prior()
    assert abs(p.requirement(m,p.X0,p.K,0)-.25648)<5e-6
    for k in (11.5,16,32):
        assert abs(m.pulse(p.X0,k)-p.requirement(m,p.X0,k,0))<1e-12
        for w in (0,.1,.2):
            f=p.requirement(m,p.X0,k,w)
            u=p.logistic(m.boundary(k))
            for delta in (-.0001,.0001):
                q=p.d.action(p.X0,k,f+delta)
                y=p.combine(p.X0,p.logistic(m.logit(q)),w)
                assert (y-u)*delta>0
    assert p.requirement(m,p.X0,p.K,1) is None
    with pytest.raises(ValueError):
        p.requirement(m,0,p.K,0)


def test_majority_and_basin_are_different():
    m=p.d.Mass(19,19,36,1)
    assert m.logit(.5)>0 and m.boundary(1.6)>.87
    assert p.requirement(m,-.4,1.6,0) is None
    n=p.d.Mass(36,1,19,19)
    assert n.logit(.5)<0
    assert abs(p.requirement(n,-2,1.6,0)-.17123)<1e-5
    assert -.13<n.trace(0,1.6,200)[-1]<-.12


def test_exact_exploration_budget():
    tape=(np.arange(p.N)[::-1],np.linspace(0,1,p.N,endpoint=False))
    for name in ("pulse","split","late","prior"):
        quotas=[p.draw(p.K,p.X0,f,tape) for f in p.ARMS[name][2]]
        assert sum(u for _,u in quotas)==25600
        for take,u in quotas:
            assert int(take[tape[0]<u].sum())==u//2
    with pytest.raises(ValueError):
        p.draw(1,0,33,tape)


def test_adjustment_recovers_balanced_expected_masses():
    for q in (.01,.4,.77):
        # First row has New correct. The last two have Old correct.
        outcomes=np.array([[-1,9],[4,-1],[1,0]])
        values=[]
        for take in (False,True):
            values.append(p.submit(np.full(3,take),outcomes[:,int(take)],q,True))
        assert np.allclose(np.array([1-q,q])@values,[2,2])
    m=check.prior()
    data=p.predict(m)
    assert all(isclose(v,p.logistic(m.logit(.5))) for v in data["adjust"])


def test_multifield_sign_can_reverse():
    # Blind client contains all three. The focal value is the last to be tried.
    def gain(word):
        for j in (1,2):
            if word==1<<j:
                word=0
        return abs(int(word==0)-int((word^1)==0))
    assert gain(6)==0<gain(1)==1
