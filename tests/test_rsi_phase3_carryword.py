from itertools import product

import numpy as np
import pytest

from research.llm_rsi.phase3 import carryword as h, rewrite_credit as c

r=h.r


def test_every_translation_window():
    assert h.compatibility()==60
    assert h.code(1)==h.TILES


@pytest.mark.parametrize("reward",[True,False])
def test_every_proper_subset_hides_the_payoff(reward):
    for width,ids in [(1,[0,1,3,2]),(2,[5,0,14,15,2,4,3,9]),(3,list(range(9)))]:
        n,x,y=h.case(width,ids,reward=reward)
        b=r.initial("ab",n)
        p=tuple(h.code(width)[i] for i in ids)
        assert r.matrix(x,n,"ab")==r.matrix(y,n,"ab")
        for k in range(1<<len(ids)):
            small=tuple(item for j,item in enumerate(p) if k>>j&1)
            got=r.reduce("ab",b+small,[x])[0][0]
            if len(small)==len(ids):
                assert got==y
            else:
                assert len(got)==len(x)-2*(not reward)
        days,out=c.expose("ab",b,[x],p,details=True)
        assert [d["rules"] for d in days]==[(item,) for item in p]
        assert out==[y]
        assert r.reduce("ab",b+h.TILES,[x])[0]==out
        stats=c.measure("ab",b,[x],p)
        expected=np.zeros_like(stats.gain)
        expected[0,0]=expected[1,-1]=2 if reward else -2
        np.testing.assert_array_equal(stats.gain,expected)


def test_all_short_tapes_and_repeated_switches():
    for size in range(1,6):
        cases=[h.case(1,sequence,reward=flag)
               for sequence in product(range(4),repeat=size) for flag in (True,False)]
        n=cases[0][0]
        bank=r.initial("ab",n)
        for mask in range(16):
            options=tuple(p for j,p in enumerate(h.TILES) if mask>>j&1)
            out,_=r.reduce("ab",bank+options,[x for n,x,y in cases])
            for j,(_,x,y) in enumerate(cases):
                enabled=all(mask>>(j//2//(4**i)%4)&1 for i in range(size))
                if enabled:
                    assert out[j]==y
                else:
                    assert len(out[j])==len(x)-2*(j%2)


def reference(g,bank,x,options):
    """Slow prefix switching without the native reducer or normalized trie."""
    def pick(stack,bank):
        for u,v in sorted(bank,key=lambda pair:len(pair[0])):
            if len(u)>len(stack):
                break
            shift=stack[-1]-u[-1]
            if shift>=0 and shift%len(g)==0 and all(a+shift==b for a,b in zip(u,stack[-len(u):])):
                return u,v
        return None
    def apply(stack,todo,p):
        if p:
            u,v=p
            todo=bytes(t+stack[-1]-u[-1] for t in v)+todo
            stack=stack[:-len(u)]
        return stack,todo
    def finish(stack,todo,policy):
        while todo:
            stack,todo=stack+todo[:1],todo[1:]
            stack,todo=apply(stack,todo,pick(stack,policy))
        return len(stack)
    full=bank+options
    gain=np.zeros((2,len(options)),int)
    for j,(active,other) in enumerate([(bank,full),(full,bank)]):
        stack,todo=b"",x
        while todo:
            stack,todo=stack+todo[:1],todo[1:]
            small=pick(stack,bank)
            large=pick(stack,full)
            if small!=large:
                a=finish(*apply(stack,todo,small),other)
                b=finish(*apply(stack,todo,large),other)
                gain[j,options.index(large)]+=a-b
            stack,todo=apply(stack,todo,pick(stack,active))
    return gain


def test_each_credit_including_shadowed_suffixes_and_zero_bytes():
    rng=np.random.default_rng(43)
    for g in ("ab","ad","abc"):
        first=r.initial(g,5)
        # Split a full starter, and include a shadowed long cancellation.
        bank=first[::2]+((bytes(4),b""),)
        p=first[1::2]
        words=[b"",bytes(4)]+[bytes(row) for row in rng.integers(4*len(g),size=(12,16),dtype="u1")]
        got=c.measure(g,bank,words,p)
        truth=sum(reference(g,bank,x,p) for x in words)
        np.testing.assert_array_equal(got.gain,truth)
        for i,d in enumerate([bank,bank+p]):
            out,_=r.reduce(g,d,words)
            np.testing.assert_array_equal(got.lengths[:,i],list(map(len,out)))
        assert c.expose(g,bank,words,p)[1]==out


def test_pooled_and_six_disjoint_profiles_share_the_same_inputs():
    from research.llm_rsi.phase3 import carryword_build as trial
    f=trial.f
    g="ab"
    base=r.initial(g,f.WIDTH)
    p=f.full(g,f.WIDTH)[len(base):][:120]
    pages=[page[:2] for page in trial.inputs(g,42)]
    ties=np.arange(len(p))
    for mode in trial.ARMS:
        bank,work=trial.build(g,pages,p,ties,mode)
        assert tuple(p[i] for i in work["ids"])==bank[len(base):]
        assert len(set(work["ids"]))==96
        if mode!="short":
            assert work["scans"]==12*(4 if mode.endswith(("backward","forward")) else 1)
        if mode=="count":
            _,hits,_,_=r.profile(g,base,sum(pages,[]),p)
            assert tuple(work["ids"])==f.select(hits[len(base):],96,ties)
        if mode=="adaptive_count":
            _,hits,_,_=r.profile(g,base,pages[0],p)
            assert tuple(work["ids"][:16])==f.select(hits[len(base):],16,ties)
