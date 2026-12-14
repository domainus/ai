from itertools import permutations

import numpy as np
import pytest

from research.llm_rsi.phase3 import unique_mix as mix,unique_orbit as o

u=o.u


def direct(n,t,method,graphs,tape):
    fixed=np.full(len(graphs),tape,np.uint64)
    if method in o.sweep.d.METHODS:
        tr,_=o.sweep.d.run(n,graphs,fixed,t,method)
    else:
        coef,terms=o.sweep.fixed(method)
        tr=u.run(n,graphs,fixed,t,coef,products=terms)
    return tr.audit(n,graphs)


def ordered(n):
    codes=np.arange(1<<len(u.pairs(n)),dtype=np.uint64)
    bits=np.bitwise_count(codes)
    return codes[np.argsort(bits,kind="stable")][:len(o.orbits(n).labels)]


def test_column_types():
    for n in (4,5,6):
        tab=o.orbits(n)
        graphs=ordered(n)
        assert np.array_equal(np.bincount(tab.labels)[1:],tab.size)
        for i,(m,c) in enumerate(zip(tab.representatives,tab.size),1):
            perm=np.array(list(permutations(range(n))))
            codes=o.relabel(n,np.repeat(m,len(perm)),perm)
            assert len(np.unique(codes))==c
            assert np.array_equal(graphs[tab.labels==i],np.unique(codes))


def test_every_leaf():
    for n,t,tape in ((4,7,7),(5,5,2**64-1),(6,13,287)):
        tab=o.orbits(n)
        graphs=ordered(n)
        for method in ("balance","short","review",*o.sweep.d.METHODS):
            hit=direct(n,t,method,graphs,tape)
            exact,_=o.census(n,t,method,tape)
            assert np.array_equal(exact,np.bincount(tab.labels[hit],minlength=len(exact)+1)[1:])


def test_portfolio_dual():
    tab=o.orbits(6)
    p=np.array([o.census(6,11,name,99)[0] for name in ("stars","review","offered")])
    x=mix.propose(tab,p)
    means,lo,hi=mix.certify(tab,p,x)
    assert 0<=hi-lo<1e-8
    assert np.allclose(np.array(means,float),tab.grade(np.array(x)@p/mix.GRID).mean(0))
    # Any mixture in the test lattice must lie below the supporting plane.
    for i in range(21):
        for j in range(21-i):
            assert tab.grade(np.array([i,j,20-i-j])@p/20).mean()<=float(hi)+1e-13
    assert sum(mix.population(tab))==1


def test_guard():
    a=np.array([3],np.uint64)
    with pytest.raises(ValueError):
        o.relabel(4,a,np.array([[0,1,2,2]]))
    for t,tape in ((0,4),(25,5),(5,-1),(4,1<<64)):
        with pytest.raises(ValueError):
            o.census(4,t,"balance",tape)
    with pytest.raises(ValueError):
        mix.certify(o.orbits(4),np.zeros((1,5)),[0])
