"""Witness, solver likelihood and model gradient checks for the addition compiler."""

from itertools import combinations

import numpy as np
import pytest

from research.llm_rsi.phase3 import factors as domain, factor_search as s, factor_fit as f


def test_program_and_reused_intermediate():
    job = domain.Job(4, ((0,1,2), (0,1,3)))
    assert domain.emit(job,[1]) == [(0,1),(4,2),(4,3)]
    assert domain.verify(job, [(0,1),(4,2),(4,3)],3)
    assert not domain.verify(job,[(0,0),(4,2),(4,3)],3)
    assert not domain.verify(job,[(0,1),(4,2),(4,3)],2)
    assert not domain.verify(job,[(0,1),(4,2),(4,4)],3)
    assert not domain.verify(job,[(0,4),(4,2),(4,3)],3)
    with pytest.raises(ValueError):
        domain.emit(job,[2])
    with pytest.raises(ValueError):
        domain.Job(5,((0,2,1),))


def test_reference_all_three_row_subsets():
    pytest.importorskip("scipy")
    triples=list(combinations(range(5),3))
    for rows in combinations(triples,3):
        job=domain.Job(5,rows)
        opt=min(k for k in range(1,4) if any(np.isin(job.options,p).any(1).all()
                  for p in combinations(np.unique(job.options),k)))
        assert len(domain.reference(job))==opt


def tape(job,ids,theta,peel):
    remaining=job.options
    logp=0.
    for chosen in ids:
        count=np.bincount(remaining.ravel())
        forced=None
        values={}
        for triple in remaining:
            for p in triple:
                a,b=sorted(count[q] for q in triple if p!=q)
                if peel and b==1 and forced is None:
                    forced=p
                counts=tuple(min(x,s.CAP) for x in (count[p],a,b))
                values[p]=values.get(p,0)+theta[s.IDS[counts]]
        if forced is None:
            logp+=values[chosen]-np.logaddexp.reduce(list(values.values()))
        else:
            assert chosen==forced
        remaining=remaining[~(remaining==chosen).any(1)]
    assert len(remaining)==0
    return logp


@pytest.mark.parametrize("peel",[False,True])
def test_dynamic_gradient_and_zero_scores(peel):
    rng=np.random.default_rng(9236)
    for n in (6,11):
        job=domain.sample(n,1.1,9232)
        for w in (np.zeros(s.DIM),rng.normal(size=s.DIM)):
            path=s.run(job,w,4,0,peel=peel,gradient=True)
            path.replay(job)
            assert np.array_equal(s.run(job,w,4,0,peel=peel).words,path.words)
            v=rng.normal(size=s.DIM)
            for i,(word,k) in enumerate(zip(path.words,path.sizes)):
                def current(t):
                    return tape(job,word[:k],w+t*v,peel)
                assert current(0)==pytest.approx(path.info[i,2])
                assert path.gradient[i]@v==pytest.approx((current(1e-5)-current(-1e-5))/2e-5,abs=2e-7)


def test_two_draw_gradient_average():
    p=np.array([.3,.7])
    lengths=np.array([5.,3.])
    scores=(np.eye(2)-p)
    actual=sum(p[i]*p[j]*f.contrast(lengths[[i,j]],scores[[i,j]]) for i in (0,1) for j in (0,1))
    assert np.allclose(actual,(p*lengths)@scores)


def test_factorized_update_matches_dense():
    torch=pytest.importorskip("torch")
    from research.llm_rsi.phase3 import factor_lora as lm
    head=object.__new__(lm.Head)
    gen=torch.Generator().manual_seed(518)
    head.x=torch.randn(21,9,generator=gen)
    head.core=torch.randn(21,4,generator=gen)
    head.eps=1e-6
    head.read=torch.randn(4,generator=gen)
    m=torch.nn.functional.normalize(head.x.mean(0),dim=0)
    head.residual=head.x-torch.outer(head.x@m,m)
    a,b=head.init(99,rank=2)
    b=torch.randn(2,4,generator=gen,requires_grad=True)
    w=(a,b)
    delta=(torch.eye(len(m))-torch.outer(m,m))@a@b*8.
    truth=head.logits(head.core+head.x@delta)
    pred=head(w)
    assert torch.allclose(truth,pred,atol=2e-5)
    for x,y in zip(torch.autograd.grad(truth.sum(),w),torch.autograd.grad(pred.sum(),w)):
        assert torch.allclose(x,y,atol=4e-4)
