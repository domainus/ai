import numpy as np
import pytest

from research.llm_rsi.phase3 import rewrite as r


def normal(g,rules,word):
    # Deliberately use concrete translations, no trie.
    m=len(g)
    lookup={}
    for u,v in rules:
        for s in range(0,len(g)*7-max(u),m):
            lookup[bytes(j+s for j in u)]=bytes(j+s for j in v)
    while True:
        for end in range(1,len(word)+1):
            for i in range(end-1,-1,-1):
                if word[i:end] in lookup:
                    word=word[:i]+lookup[word[i:end]]+word[end:]
                    break
            else:
                continue
            break
        else:
            return word


def test_two_register_actions_and_padding():
    assert [r.matrix(bytes([i]),2,"abcde") for i in range(5)]==list(r.GATES.values())
    words=[b"",b"\0",b"\0\0",b"\x01\x00",b"\0\1\0\0"]
    new,count=r.reduce("ab",r.initial("ab",3),words)
    assert new==[b"",b"\0",b"",b"\x01\x00",b"\0\1"]
    assert sum(count)==2


@pytest.mark.parametrize("g",["ab","ac","ce","ad","bca","edb","abcde"])
def test_minimal_obstructions_are_complete(g):
    rules,words=r.basis(g)
    assert len(words)==168
    key={r.matrix(w,3,g):w for w in words}
    assert len(key)==168
    tasks=[w+bytes([i]) for w in words for i in range(2*len(g))]
    got,_=r.reduce(g,rules,tasks)
    assert all(key[r.matrix(a,3,g)]==b for a,b in zip(tasks,got))
    for u,v in rules:
        assert u[:-1] in words and u[1:] in words and v in words


def test_every_four_wire_extension_and_necessary_left_sides():
    rules,words=r.basis("ab",4)
    assert len(words)==20160 and len(rules)==6387
    assert sum(3-max(u)//2 for u,v in rules)==6481
    key={r.matrix(w,4,"ab"):w for w in words}
    tasks=[w+bytes([i]) for w in words for i in range(6)]
    out,_=r.reduce("ab",rules,tasks)
    assert all(key[r.matrix(a,4,"ab")]==b for a,b in zip(tasks,out))


def test_new_rules_are_real_overlaps_and_simplify_in_context():
    g="ab"
    rules=r.initial(g,8)
    pool=r.conflicts(g,rules)
    assert len(pool)==4076
    assert all(r.matrix(u,5,g)==r.matrix(v,5,g) for u,v in pool)
    result=set(r.finish(g,rules,list(pool)))-{None}
    assert len(result)==1111
    added=tuple(dict(sorted(result)).items())[:12]
    rules+=added
    rng=np.random.default_rng(5194)
    words=[bytes(row) for row in rng.integers(14,size=(30,56),dtype=np.uint8)]
    out,_=r.reduce(g,rules,words)
    for w,v in zip(words,out):
        assert normal(g,rules,w)==v
        assert r.matrix(w,8,g)==r.matrix(v,8,g)
        assert r.order(v)<=r.order(w)


def test_validation_before_native_call():
    rules=r.initial("ab",4)
    for bad in [(b"\1",b""),(b"\0",b"\0"),(b"\1",b"\0\1"),
                (b"\2\2",b""),(b"\3\3",b"\1")]:
        with pytest.raises(ValueError):
            r.reduce("ab",rules+(bad,),[b"\1"])
    for w in [b"\xff",b"\x3e"]:
        with pytest.raises(ValueError):
            r.reduce("ab",rules,[w])


def test_inverse_transpose_has_identical_shortlex_relations():
    for g in ("ad","ce","acb","bdca"):
        swap=g.translate(str.maketrans("abcde","baced"))
        assert r.basis(g)==r.basis(swap)


def test_new_parent_can_do_more_than_renormalize_old_conflicts():
    from research.llm_rsi.phase3 import rewrite_census as c
    known=dict(r.basis("ab",4)[0]).keys()-dict(r.initial("ab",4)).keys()
    assert len(known)==6292
    for live,again,expected in [(True,False,[101,3,0]),(False,True,[101,1,0]),(True,True,[101,4,0])]:
        rows=c.bank("ab",4,6,5,known,feedback=live,recheck=again)
        assert [x["necessary"] for x in rows]==expected
        assert all(x["necessary"]<=x["added"]<=x["questions"] for x in rows)


@pytest.mark.parametrize("g",["ab","cd"])
def test_counterfactuals_match_independent_single_insertions(g):
    rules=r.initial(g,7)
    p=r.conflicts(g,rules,4,7)
    avail=tuple(dict(sorted(set(r.finish(g,rules,list(p)))-{None})).items())
    rng=np.random.default_rng(390)
    words=list(map(bytes,rng.integers((7-1)*len(g),size=(24,160),dtype=np.uint8)))
    base,uses=r.reduce(g,rules,words)
    plain,count,zero,n=r.profile(g,rules,words,avail)
    assert plain==base and n==0 and not zero.any()
    assert np.array_equal(uses,count[:len(rules)])
    pre,hits,delta,work=r.profile(g,rules,words,avail,True)
    assert pre==base and np.array_equal(hits,count)
    assert 0<work<=sum(hits[len(rules):])
    for j,rule in enumerate(avail):
        out,used=r.reduce(g,rules+(rule,),words)
        assert delta[j]==sum(map(len,base))-sum(map(len,out))
        assert bool(hits[len(rules)+j])==bool(used[-1])


def test_canonical_word_needs_borrowed_wire():
    w=b"\x04\x03\x05\x03\x04"
    v=b"\x00\x03\x01\x03\x00"
    assert r.matrix(w,4,"de")==r.matrix(v,4,"de") and r.order(v)<r.order(w)
    assert r.orient(w,v,2) is None
    with pytest.raises(ValueError,match="outside the input span"):
        r.basis("de",4)
