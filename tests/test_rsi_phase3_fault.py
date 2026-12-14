from collections import Counter
from itertools import product
from random import Random

import pytest

from research.llm_rsi.phase3.fault import Fault,execute,sort_gates,suffix
from research.llm_rsi.phase3.fault_clause import compile_fault,holds,multiplicity
from research.llm_rsi.phase3.fault_count import count_two


def test_every_unsorted_target_is_the_only_failure():
    for n in range(2,8):
        words=list(product(range(2),repeat=n))
        for y in words:
            if y==tuple(sorted(y)):
                with pytest.raises(ValueError):
                    list(suffix(y))
                continue
            gates=list(suffix(y,complete=True))
            assert all(0<=i<j<n for i,j in gates)
            for x in words:
                assert (execute(x,gates[:-1])!=tuple(sorted(x)))==(x==y)
                assert execute(x,gates)==tuple(sorted(x))


def test_large_nonpowers_and_wire_validation():
    rng=Random(4)
    for n in [2,3,9,31,52,127,239]:
        x=rng.sample(range(n),n)
        assert execute(x,sort_gates(range(n)))==tuple(range(n))
        y=(1,*[rng.randrange(2) for _ in range(n-2)],0)
        p=Fault((),y)
        assert p.confirms(y) and p.run(y,complete=True)==tuple(sorted(y))
        assert p.run(x2:=tuple(int(t<n//2) for t in x),complete=True)==tuple(sorted(x2))
    for row in [((0,1),(1,2)),((2,1),),((0,3),)]:
        with pytest.raises(ValueError):
            Fault((row,),(1,0,0))


def test_paths_cycles_shared_edges_and_missing_gates():
    rng=Random(0)
    for n in range(2,9):
        words=list(product(range(2),repeat=n))
        for d in range(3):
            for _ in range(6):
                layers=[]
                for k in range(d):
                    perm=rng.sample(range(n),n)
                    layers.append(tuple(tuple(sorted(pair)) for pair in
                                 zip(perm[::2],perm[1::2]) if rng.random()<.8))
                calc=Fault(tuple(layers),words[-2])
                count=Counter(map(calc.prefix,words))
                for y in words:
                    if y!=tuple(sorted(y)):
                        assert count_two(Fault(tuple(layers),y))==count[y]
    assert count_two(Fault((((0,1),(2,3)),)*2,(0,1,0,1)))==4
    n=1000
    disjoint=tuple((j,j+1) for j in range(0,n,2))
    assert count_two(Fault((disjoint,),(0,1)*(n//2)))==2**(n//2)


@pytest.mark.parametrize("cnf",[
    [(1,)], [(-2,)], [(1,),(-1,)], [(1,2)], [(1,2,-1)], [(1,1),(-1,)],
    [(1,-2),(2,)], [(1,),(-2,),(-1,)]
])
def test_three_matchings_both_directions(cnf):
    e=compile_fault(cnf)
    variables=sorted(set(e.order))
    wanted=set()
    for values in product((0,1),repeat=len(variables)):
        truth=dict(zip(variables,values))
        if all(any(holds(l,truth) for l in c) for c in cnf):
            wanted.add(values)
            x=e.encode(truth)
            assert e.program.confirms(x)
            assert e.decode(x)==truth
        else:
            with pytest.raises(ValueError):
                e.encode(truth)
    actual=Counter()
    for x in product(range(2),repeat=e.program.n):
        if e.program.reject(x):
            truth=e.decode(x)
            actual[tuple(truth[i] for i in variables)]+=1
    assert set(actual)==wanted
    for key in wanted:
        assert actual[key]==multiplicity(cnf,dict(zip(variables,key)))
    with pytest.raises(ValueError):
        count_two(e.program)


def test_three_layer_size_and_crossed_occurrences():
    clauses=[(1,-2,3),(-3,-2,-1),(2,3),(-1,4,5),(5,-5),(-2,)]
    e=compile_fault(clauses)
    assert e.program.n==5*sum(map(len,clauses))
    assert len(e.program.layers)==3
    for a in product((False,True),repeat=5):
        truth=dict(enumerate(a,1))
        if all(any(holds(l,truth) for l in c) for c in clauses):
            x=e.encode(truth)
            assert e.decode(x)==truth
            assert e.program.confirms(x)
            assert e.program.run(x,complete=True)==tuple(sorted(x))
    for clauses in ([],[()],[(-1,0)],[(1,2,3,4)],[(True,)]):
        with pytest.raises(ValueError):
            compile_fault(clauses)


def test_every_perfect_failure_decodes():
    for cnf in [[(1,)],[(1,2)],[(1,),(-1,)]]:
        enc=compile_fault(cnf,perfect=True)
        p=enc.program
        network=p.as_network()
        got=set()
        for x in product(range(2),repeat=p.n):
            if p.reject(x):
                assert network.front(x)==network.target
                got.add(tuple(sorted(enc.decode(x).items())))
        if len(cnf)>1:
            assert not got
        else:
            assert len(got)==2**len(cnf[0])-1


def test_padding_preserves_existence_but_changes_the_fibers():
    # Walk backwards through the comparisons. Enumerate only failing inputs.
    def fibers(clauses):
        enc=compile_fault(clauses,perfect=True)
        p=enc.program
        states=[p.target]
        for row in reversed(p.layers):
            for i,j in reversed(row):
                prior=[]
                for x in states:
                    if x[i]<=x[j]:
                        prior.append(x)
                    if x[i]<x[j]:
                        y=list(x)
                        y[i],y[j]=1,0
                        prior.append(tuple(y))
                states=prior
        return Counter(tuple(enc.decode(x)[j] for j in (1,2,3)) for x in states)

    f=fibers([(1,2,3)])
    assert [f[a] for a in product((0,1),repeat=3)]==[0,16,16,128,16,144,144,960]
    assert fibers([(1,2),(3,)])[1,1,1]==256
    assert fibers([(3,),(1,2)])[1,1,1]==288


def test_perfect_inverse_and_independent_replay():
    import numpy as np
    from research.llm_rsi.phase3.comparator_search import solve

    clauses=[(1,-2,3),(-3,-2,-1),(2,3),(-1,4,5),(5,-5),(-2,)]
    for extra in [[],[(2,)]]:
        enc=compile_fault(clauses+extra,perfect=True)
        p=enc.program
        network=p.as_network()
        assert p.n==8*sum(map(len,clauses+extra))
        keys=np.random.default_rng(7).integers(2**63,size=4,dtype=np.uint64)
        for order in ("early","late","any","tight","sure"):
            for rule in ("coin","prior","mode","sample"):
                xs,counts=solve(network,keys,limit=5000,order=order,branch=rule)
                assert (counts[:,0]==int(not extra)).all()
                if not extra:
                    for x in xs:
                        assert p.confirms(x) and network.verify(x)
                        assert p.reject(enc.encode(enc.decode(x)))


def test_permuted_network_search_and_omission():
    import numpy as np
    from research.llm_rsi.phase3 import comparator as m,comparator_search as s
    rng=np.random.default_rng(11)
    for n in (2,4,6,8):
        words=list(product(range(2),repeat=n))
        for d in (1,2,4):
            for family in ("mixed","split"):
                job=m.instance(4,n,d,family=family)
                for x in words:
                    assert (job.front(x)==job.target)==job.verify(x)
                    assert job.replay(x,complete=True)==tuple(sorted(x))
                for k in range(20):
                    q=tuple(map(int,rng.permutation(n)<n//2))
                    net=m.Network(job.layers,q)
                    expected=any(net.witnesses())
                    values,out=s.solve(net,rng.bit_generator.random_raw(3),limit=5000,
                                order=("early","late","any","tight","sure")[k%5],
                                branch=("coin","prior","mode","sample")[k//5])
                    assert (out[:,0]==int(expected)).all()
                    if expected:
                        assert all(net.verify(x) for x in values)
    job=m.instance(44,32,7)
    x,c=s.solve(job,[1,2],limit=0)
    assert (c[:,0]==-1).all() and (x==-1).all()
