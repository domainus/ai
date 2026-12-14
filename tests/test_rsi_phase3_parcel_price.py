from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research.llm_rsi.phase3 import parcel, parcel_fit, parcel_price as law, parcel_step as a


def forest():
    # Two recoverable roots, an unavoidable loss, and a forced interior
    # equality. The two roots can demand contradictory off-path prices.
    jobs = SimpleNamespace(size=3)
    rows = np.zeros((12,10),np.int32)
    rows[:,0] = [-1,-1,-1,0,0,1,1,3,3,4,5,6]
    rows[:,4] = [0,0,0,1,1,1,1,2,2,2,2,2]
    rows[[7,10],5] = 1
    rows[:,3] = np.arange(12)
    x = np.random.default_rng(44).integers(10,size=(12,26))
    return parcel.Tree(jobs,rows,x,None)


def test_every_assignment_and_root_budget():
    g = forest()
    feasible = []
    for u in product((0,1),repeat=6):
        labels = g.hit.copy()
        labels[[0,1,3,4,5,6]] = u
        ok = all(labels[i] in labels[g.children(i)] for i in (0,1,3,4,5,6))
        if ok:
            law.verify(g,labels)
            feasible.append(labels)
        else:
            with pytest.raises(ValueError):
                law.verify(g,labels)
    x = np.array(feasible)
    rng = np.random.default_rng(53)
    for _ in range(50):
        c = rng.integers(-3,4,len(g.rows))
        q = law.quote(g,c)
        curve = []
        for budget in range(4):
            best,y = q.buy(budget)
            law.verify(g,y)
            assert best==y@c==(x[x[:,:3].sum(1)>=2-budget]@c).max()
            curve.append(best)
        assert np.all(np.diff(curve,2)<=0)


def test_deadline_probability_includes_sibling_fallback_and_derivative():
    g = forest()
    # First root. On branch 3, both leaves fit in the remaining
    # budget. On branch 4, the last draw can only open 3.
    z = torch.zeros(len(g.rows),dtype=torch.float64,requires_grad=True)
    p = a.Exam(g).probability(z)
    np.testing.assert_allclose(p.detach().numpy(),[.5,.5,0])
    grad = torch.autograd.grad(p[0],z)[0]
    assert grad[3]==.25 and grad[4]==-.25
    assert torch.count_nonzero(grad)==2


def test_one_step_and_label_adjoint():
    g = forest()
    r = parcel_fit.Ranker(g,493)
    z = np.zeros(len(g.rows))
    v = parcel_fit.continuation(g,z)
    r.fit(g,g.edges,v,3)
    y = torch.tensor(v,dtype=torch.float32,requires_grad=True)
    exam = a.Exam(g)
    expected = a.adam(r,g,y,create_graph=True)
    value = exam.probability(a.logits(r,g,expected)).mean()
    d = torch.autograd.grad(value,y)[0]
    def step(delta):
        alt = y.detach().clone()
        alt[3] += delta
        return exam.probability(a.logits(r,g,a.adam(r,g,alt))).mean().item()
    diff = (step(.001)-step(-.001))/.002
    assert abs(d[3].item()-diff)<1e-4
    r.fit(g,g.edges,v,1)
    for x,y in zip(a.weights(r),expected):
        torch.testing.assert_close(x,y,atol=1e-7,rtol=1e-6)


def test_queue_success_after_return_to_a_sibling():
    g = forest()
    # 1 -> 5 opens 10 (a dead end here). Returning to 6 still wins.
    g.hit[6] = 1
    g.hit[10] = 0
    z = torch.linspace(-1,1,len(g.rows),dtype=torch.float64)
    # Move 11 to the third root so the successful node 6 has no children.
    g.parent[11] = 2
    g.depth[11] = 1
    g.__post_init__()
    p = a.Exam(g).probability(z)
    assert p[1].item()==pytest.approx(1)
    assert p[0].item()==pytest.approx(torch.sigmoid(z[3]-z[4]).item())


def test_price_reassignment_and_mixed_reward():
    from research.llm_rsi.phase3 import parcel_cycle as trial

    g = forest()
    r = parcel_fit.Ranker(g,17)
    h = trial.Panel(g,r)
    y = parcel_fit.continuation(g,np.zeros(len(g.rows)))
    r.fit(g,g.edges,y,2)
    for first in (True,False):
        target,prediction = trial.assign(r,g,h,first,y)
        assert target[:3].tolist()==[1,1,0]
        assert np.isfinite(prediction)
        old = h.values(r)
        torch.testing.assert_close(old,h.values(r,a.weights(r)))
        assert torch.all(old[:,0]<=old[:,1]) and torch.all(old[:,1]<=old[:,2])
        trial.direct(r,h,h,first)
        assert torch.isfinite(h.values(r)).all()
