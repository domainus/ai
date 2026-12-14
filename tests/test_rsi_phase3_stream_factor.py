from random import Random

import pytest

from research.llm_rsi.phase3 import stream_census as ex, stream_factor as f


def test_compose_and_remove_a_counter():
    for i in range(7):
        for j in range(10):
            p,t=f.overflow(i),f.overflow(j)
            assert f.chain(p,t)==f.overflow(i+j)
            r,work=f.divide(t,p)
            assert r==(f.overflow(j-i) if i<=j else None)
            assert work<=2*(i+1)*(j+1)


def test_quadratic_residual_and_cancellation():
    for u in (1,2,4,7):
        for v in (2,5,6):
            p=ex.guard(u,1)
            t=ex.guard(v,2)
            r,_=f.divide(t,p)
            assert len(r.rows)==u*v
            assert f.chain(p,r)==t
            assert f.divide(f.identity(4),p)[0]==p


def test_complete_means_from_every_state():
    # Hidden initial selection between a working state and a sink.
    p=f.Filter((((1,0),(2,0)),((1,1),(1,2)),((2,0),(2,0))))
    assert not p.complete()
    assert ex.reference(p,p)==f.identity(2)
    with pytest.raises(ValueError):
        f.divide(p,p)


def test_random_residuals_and_compositions():
    rng=Random(9262)
    filters=sorted(ex.binary(),key=lambda f:f.rows)
    complete=[p for p in filters if p.complete()]
    assert (len(filters),len(complete))==(873,212)
    for _ in range(350):
        p,q=rng.choices(complete,k=2)
        r=rng.choice(filters)
        assert f.divide(r,p)[0]==ex.reference(r,p)
        t=f.chain(p,q)
        assert t.complete()
        s=f.chain(t,r)
        assert f.divide(s,t)[0]==r
        assert f.divide(f.divide(s,p)[0],q)[0]==r
        tape=[rng.randrange(3) for _ in range(40)]
        assert s(tape)==r(q(p(tape)))


def test_a_unique_residual_can_require_running_parity():
    from research.llm_rsi.phase3 import stream_word as w
    # One borrow remembers the previous real event. U is bit 1, V is 0.
    p=f.Filter((((1,1),(0,2)),((1,2),(0,1))))
    d=("-","Y","X")
    u=("|",("&","X",d),("&","Y",("~",d)))
    v=("|",("&","Y",d),("&","X",("~",d)))
    for t,a in ((u,1),(v,2)):
        m=w.build(0,lambda q,x:(q,0) if x in (0,3) else
                  (p.step(q,x)[0],p.step(q,x)[1]==a))
        # The ports have disjoint inputs by contract.
        word=w.compose(t,("&","X",("~","Y")),("&","Y",("~","X")))
        assert w.witness(w.compile_word(word),m) is None
    r,_=f.divide(f.identity(2),p)
    assert r((1,)*6)==(1,2,1,2,1,2)
    assert f.chain(p,r)==f.identity(2)
