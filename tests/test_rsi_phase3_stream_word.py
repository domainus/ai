from itertools import product
from random import Random

from research.llm_rsi.phase3 import stream_word as s


def test_machine_computation_and_short_witnesses():
    rng=Random(9260)
    a="X"
    for _ in range(45):
        t="Y"
        for _ in range(rng.randrange(2,9)):
            op=rng.choice(s.BINARY+s.UNARY)
            t=(op,t) if op in s.UNARY else (op,t,rng.choice(s.BASE))
        m=s.compile_word(t)
        h=m.minimal()
        for w in (1,5,13,30,83):
            x,y=rng.randrange(1<<w),rng.randrange(1<<w)
            assert m(x,y,w)==h(x,y,w)==s.run(t,x,y,w)
        assert h.minimal()==h
        assert s.inertia(h)<=s.measure(t)[-1]
        old=s.compile_word(a)
        sep=s.witness(old,m)
        if sep is not None:
            assert s.run(a,*sep)!=s.run(t,*sep)
            for n in range(1,min(4,sep[2])):
                assert all(s.run(a,x,y,n)==s.run(t,x,y,n)
                           for x,y in product(range(1<<n),repeat=2))
        assert (sep is None)==(old.minimal()==h)
        a=t


def test_clearing_set_bits_has_exact_memory_depth():
    expr="X"
    for k in range(8):
        target=s.build(0,lambda q,a:(min(k,q+(a&1)),(a&1) and q==k))
        compiled=s.compile_word(expr)
        assert s.witness(target,compiled) is None
        assert s.inertia(target)==s.measure(expr)[2]==k
        expr=("&",expr,("+",expr,"T"))


def test_stateful_hold_and_an_impossible_specification():
    # After each event X sets the latch, else Y resets it. Use a carry gate.
    propagate=("|","X",("~","Y"))
    prev=("^",("^",("+",propagate,"X"),propagate),"X")
    term=("|","X",("&",prev,("~","Y")))
    hold=lambda q,a: int((a&1) or (q and not a&2))
    spec=s.build(0,lambda q,a:(hold(q,a),hold(q,a)))
    assert s.witness(spec,s.compile_word(term)) is None
    toggle=s.build(0,lambda q,a:(q^(a&1),q))
    assert s.inertia(toggle)==float("inf")


def test_binomial_fibres_and_one_cell_proof():
    from math import comb
    from research.llm_rsi.phase3 import stream_count as c
    assert len(c.local())==6
    for h in range(1,9):
        m=c.counter(h)
        term=c.roundtrip(h)
        actual=s.compile_word(term)
        assert s.inertia(m)==h
        assert s.measure(term)==(4*h+3,h,h)
        assert c.counts(actual,m)==[comb(h,q) for q in range(h+1)]
        assert actual.minimal()==m.minimal()


def test_deep_word_without_enumerating_states():
    from research.llm_rsi.phase3 import stream_count as c
    h=120
    term=c.roundtrip(h)
    rng=Random(9261)
    target=c.counter(h)
    assert s.measure(term)==(4*h+3,h,h)
    swapped=s.compose(term,"Y","X")
    for _ in range(12):
        x=(rng.getrandbits(512)<<150)+(1<<150)-1
        y=rng.getrandbits(512)<<150
        assert s.run(swapped,y,x,662)==s.run(term,x,y,662)==target(x,y,662)


def test_pair_budget_and_shared_listing():
    import pytest
    from research.llm_rsi.phase3 import stream_count as c
    term=c.roundtrip(1024)
    assert s.measure(term)==(4099,1024,1024)
    assert len(s.render(term).splitlines())==4100
    with pytest.raises(OverflowError):
        s.witness(c.counter(2),c.counter(3),limit=1)


def test_short_block_bound_can_miss_cycles():
    symbols=((1,3,3,3),(1,1,0,1),(0,3,2,2),(0,1,2,3))
    m=s.build(0,lambda q,i:(symbols[i][q],q==0))
    assert s.inertia(m,blocks=2)==2
    assert s.inertia(m,blocks=3)==float("inf")
