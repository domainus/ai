"""Local derivative, group contraction counterexamples, direct lesson retraining."""

import numpy as np
import pytest

pytest.importorskip("scipy")
torch = pytest.importorskip("torch")
from research.llm_rsi.phase3 import adjoint_trial as trial

m = trial.m


def test_six_calls_looking_back_four_can_be_worse_than_three():
    for z,signs in ((.4+.9j,[1,1,1,-1,-1,1]),(.66+.73j,[-1,-1,1,1,1,1])):
        rot = np.array([[z.real,-z.imag],[z.imag,z.real]])
        assert np.linalg.norm(rot,2)<1
        d = np.array([np.linalg.matrix_power(rot.T,i)[:,0] for i in reversed(range(6))])
        for i,sign in enumerate(signs,1):
            assert sign*trial.window(d,i)[1]>0
    d = np.array([1]+[-.55**i for i in range(1,6)])[::-1,None]
    assert trial.window(d,3)[1]<0


def test_half_rule_guarantee_for_nonnormal_fixed_jacobian():
    rng = np.random.default_rng(35)
    for n in range(2,22):
        a = rng.normal(size=(9,9))
        a *= .9999/np.linalg.norm(a,2)
        v = rng.normal(size=9)
        rows = np.stack([np.linalg.matrix_power(a,k)@v for k in range(n)])
        p = rows[:n//2].sum(0)
        if n%2:
            p += rows[n//2]/2
        g = rows.sum(0)
        assert p@g>=.5*(g@g)


def test_capacity_price_gradient_cancels_a_score_shift():
    x = torch.linspace(-5,6,31,dtype=torch.float64,requires_grad=True)
    b = m.book(x,11)
    assert abs(b.sum().item()-11)<1.e-10
    torch.testing.assert_close(m.book(x+23.,11),b)
    assert torch.autograd.gradcheck(lambda t:m.book(t,11),x)
    with pytest.raises(ValueError):
        m.book(x,0)


def example():
    rng = np.random.default_rng(221)
    x = rng.normal(size=(22,7))
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    z = rng.integers(2,size=(22,11)).astype(float)
    v = rng.normal(size=(11,8))
    panel = trial.a.t.Panel(x,z,x@x.T,z@z.T)
    menu = m.c.menu(panel,v@v.T,4)
    idx = rng.integers(len(x),size=(4,5,4))
    like = np.log(np.eye(4)+.01)[None].repeat(5,axis=0)
    return menu,(m.real(z[idx]),m.real(x[idx]),m.real(like))


def test_hard_weights_reproduce_the_independent_numpy_pupil():
    menu,_ = example()
    graph = m.Graph(menu)
    model,indices = m.c.teach(menu,menu.start,30)
    g = graph.matrix(m.real(np.isin(np.arange(len(menu.left)),indices)))
    np.testing.assert_allclose(graph.words(g),model.terms,atol=1.e-11)
    np.testing.assert_allclose(graph.context(g),model.context,atol=1.e-11)


def test_full_gradient_against_retraining_and_terminal_shortcut():
    torch.set_num_threads(1)
    rng = np.random.default_rng(12)
    menu,quiz = example()
    graph = m.Graph(menu)
    w,u = rng.normal(scale=.1,size=(2,25))
    val,d = m.train(graph,w,quiz,3,30)
    val2,local = m.train(graph,w,quiz,3,30,w)
    assert val==val2
    np.testing.assert_allclose(d[-1],local[-1])
    assert (local[:-1]==0).all()
    def f(t):
        model,_ = m.deploy(graph,t,3,30)
        return m.loss((m.real(model.terms),m.real(model.context)),quiz).item()
    slope = (f(w+1.e-6*u)-f(w-1.e-6*u))/2.e-6
    assert slope==pytest.approx(d.sum(0)@u,abs=1.e-6)
    assert abs(slope-d[-1]@u)>.001
