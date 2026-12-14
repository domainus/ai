from itertools import product

import numpy as np

from research.llm_rsi.phase3 import innovations as iv


def test_all_binary_paths_preserve_success_gradient_and_each_earlier_label():
    # First can fail the screen and still finish. A biased screen must be centered too.
    action=np.array(list(product((0,1),repeat=2)))
    hit=(action[:,0]==action[:,1]).astype(float)
    p=np.column_stack([np.full(4,.35),np.where(action[:,0],.85,.15)])
    prob=np.where(action,p,1-p).prod(1)
    score=np.stack([action-p,2*(action-p)],-1)
    tangent=np.stack([p*(1-p),2*p*(1-p)],-1)
    tape=iv.Tape(hit,action.astype(bool),p,np.ones((4,2,1)),score,tangent,{})
    for a in [0,.3,1]:
        w=np.array([a])
        z,g=tape.predict(w)
        np.testing.assert_allclose(prob@z,prob@hit)
        np.testing.assert_allclose(prob@g,(prob*hit)@score.sum(1),atol=1e-14)
        # Weighted first-action errors sum to zero for either prefix.
        d=a*(action-p)
        y=iv.residual(hit,d)+d
        for b in [0,1]:
            rows=action[:,0]==b
            assert abs(prob[rows]@(y[rows,0]-hit[rows]))<1e-12


def test_perfect_suffix_teacher_removes_all_variance():
    action=np.array(list(product((0,1),repeat=2)))
    hit=action.prod(1)
    p=np.full((4,2),.5)
    p[:,1]*=action[:,0]
    safe=action.copy()
    safe[:,1]*=action[:,0]
    delta=(safe-p)*[.5,1.]
    np.testing.assert_allclose(iv.residual(hit,delta)[:,0],.25)


def test_real_drop_masks_and_costs():
    t=iv.tape(993,5,12,16,3,7)
    assert 0<t.hit.sum()<len(t.hit)
    assert t.work["expanded"]>=t.work["proofs"]>0
    assert not t.alive[~t.hit].all()
    w=np.zeros(7)
    assert np.isfinite(t.teach(w)).all()
    z,g=t.predict(w)
    np.testing.assert_array_equal(z,t.hit)
    np.testing.assert_allclose(g,t.score.sum(1)*t.hit[:,None])
