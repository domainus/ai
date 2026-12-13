"""Do the pooling instructions act on both gradients and their own evidence?"""

import numpy as np
import pytest

from research.llm_rsi.phase3 import curator as c, curator_path, symmetry as s
from research.llm_rsi.phase3 import symmetry_fit as fit, symmetry_reset as reset


def test_signed_projection_and_composition():
    p = s.planted(71)
    rng = np.random.default_rng(9)
    a,b = rng.normal(size=(2,s.P))
    y = s.apply(p,a)
    assert len(s.span(p)) == 64
    for t, sign, _ in p:
        np.testing.assert_allclose(y[s.INDEX^t],sign*y,atol=1e-12)
    np.testing.assert_allclose(y,s.apply(p,y),atol=1e-12)
    np.testing.assert_allclose(y,s.apply(p[::-1],a),atol=1e-12)
    for code in ((),p,((1,1,1),(3,-1,0))):
        np.testing.assert_allclose(s.cross(a,b), [a@b[s.INDEX^j] for j in s.INDEX],atol=1e-11)
        np.testing.assert_allclose(s.apply(code,s.cross(a,b)),s.cross(s.apply(code,a),b),atol=1e-11)
    with pytest.raises(ValueError):
        s.span(p+((p[0][0]^p[1][0],1,1),))


def test_pooled_evidence_remains_a_program():
    p = s.planted(57)
    x = s.weights(0,p)-s.MEAN
    q = s.weights(1,p)-s.MEAN
    assert abs(x@q)<.95*(x@x)
    a = np.stack([s.cross(z,z) for z in (x,q)])
    for close in (False,True):
        updated = fit.joint(a,close)
        np.testing.assert_allclose(s.apply(updated,q), q, atol=1e-10)
    for j in (0,3,5):
        options, scores = s.proposals(p[:j],p[:j],a,a)
        assert len({min(s.span(p[:j])^k) for k in options})==12
        for word in fit.hand(scores):
            assert len(fit.decode(p[:j],options,word))==j+1


def test_no_filter_reproduces_live_on_fixed_tape():
    school = s.school(5,s.planted(3),n=4)
    tape, _, _ = school.complete(())
    assert tape.data.size>0
    np.testing.assert_allclose(s.train((),tape),curator_path.fit(tape,c.START),atol=1e-12)
    assert reset.tag([[4,1,1]])==reset.tag(((4,1,1),))


def test_teacher_and_writer_are_separate():
    first = ((2,-1,1),)
    state = fit.State(first+((8,1,0),),np.zeros((2,s.P)))
    assert fit.step(4,"write1",state,first)==(state.program,first)
    assert fit.step(4,"teach1",state,first)==(first,state.program)
    assert fit.step(4,"live",state,first)==(state.program,state.program)
    assert fit.step(4,"static",state,first)==((),())
