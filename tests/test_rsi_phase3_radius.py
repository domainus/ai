"""Circuit search, independent outputs, paired credit and teacher resets."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from research.llm_rsi.phase3 import radius as r, radius_menu, xor as x, xor_law as law, xor_search


def brute(row,word,vector):
    out=[int(vector>>i)&1 for i in range(len(row))]
    for i,j in word:
        out[i]^=out[j]
    return out==[int(v&int(vector)).bit_count()%2 for v in map(int,row)]


def test_spot_check():
    a=x.tight(213,8,30,256)
    rng=np.random.default_rng(93)
    tapes=rng.bit_generator.random_raw(len(a))
    inputs=rng.integers(0,256,len(a),dtype=np.uint32)
    t,paths=x.solve(a,tapes,r.START,30)
    stats=xor_search.replay(a,paths,inputs)
    assert (t<0).any() and (t>=0).any()
    for i,(yes,seen,depth) in enumerate(stats):
        word=x.program(8,paths[i,:depth])
        assert x.check(a[i],30,word)==yes==(t[i]>=0)
        assert brute(a[i],word,int(inputs[i]))==seen
    paths[0,0]=-1
    paths[0,1]=1
    with pytest.raises(ValueError):
        xor_search.replay(a,paths,inputs)


@pytest.mark.parametrize("unique",[False,True])
def test_max_child(unique):
    from research.llm_rsi.phase3.xor_unique import HARD
    for state in (law.TRAP,HARD,law.EASY):
        t=law.cost(state)
        a=np.array([state]*64)
        keys=np.arange(len(a),dtype=np.uint64)
        ok,words,work=xor_search.beam(a,keys,t,1,unique)
        expected=state==law.EASY or (state==law.TRAP and unique)
        assert ok.any()==expected
        assert (work[:,0]<=t).all()
        ok,words,work=xor_search.beam(a,keys,t,16,unique)
        assert ok.all() and (work[:,0]<=16*t).all()
        assert all(x.check(state,t,x.program(len(state),path)) for path in words)
    with pytest.raises(ValueError):
        xor_search.beam(a,keys,t,17)


def test_credit():
    rng=np.random.default_rng(11)
    point=rng.normal(size=(5,32))*.15
    eps=rng.normal(size=(8,32))
    a=r.directions(point,eps)
    np.testing.assert_allclose(np.linalg.norm(a,axis=-1),1)
    np.testing.assert_allclose(a,r.directions(point+.5,eps))
    pair=r.symmetric(point,a,1.8)
    np.testing.assert_allclose(pair.mean(1),np.broadcast_to(point[:,None,:],a.shape),atol=1e-14)
    y=rng.normal(size=pair.shape[:-1])
    v=r.combine(a,y)
    np.testing.assert_allclose(v,-r.combine(a,y[:,::-1]))
    np.testing.assert_allclose(v,r.combine(a,3*y+5))
    np.testing.assert_array_equal(r.combine(a,y*0),0)


def test_writer():
    with pytest.raises(ValueError):
        radius_menu.parse("+3A+3A-2C+4B|")
    for name,rank in (("first",27),("second",28)):
        edits=r.bank(name)
        assert edits.shape==(32,32) and np.linalg.matrix_rank(edits)==rank


def test_reset():
    xor_search.functions()
    with ThreadPoolExecutor(4) as pool:
        s=r.School(314,r.bank("first"),pool)
        fixed=np.zeros(r.PROGRAMS)
        z=np.random.default_rng(541).normal(size=(2,r.PROGRAMS))
        a,b=r.outer(s,fixed,fixed,z)
        assert np.linalg.norm(a)>0
        c,y=r.outer(s,fixed,fixed,z)
        np.testing.assert_array_equal(a,c)
        assert b==y
        u,v,_=s.train(np.stack((a,fixed)))
        w,_,_=s.train(fixed)
        np.testing.assert_allclose(u[1],w)
        assert not np.array_equal(u[0],w)


def test_decision():
    from research.llm_rsi.phase3 import radius_score as score

    for n in range(17):
        np.testing.assert_allclose(score.RATE[n],x.rates((np.arange(16)<n)[None,:]))
    ladder={}
    for t in score.LADDER:
        def entry(hits):
            return dict(hits=[[hits]*score.MAPS],false=[0])
        data={k:entry(1) for k in score.BASE}
        for i,n in enumerate([1,5,4,5,7,6,8]):
            data[f"g{i}"]=entry(n)
        for g in score.FORK:
            for arm in ("zero","lag"):
                data[f"{arm}{g}"]=entry(3)
        ladder[str(t)]=dict(data=data,beam={k:dict(rates=[.1,.2,.3]) for k in ("raw","unique")})
    report=score.summarize(ladder,"exact")
    assert report["records"]==[1,4,6] and report["passed"]
    assert report["table"]["g6"]["star"]==score.LADDER[-1]
    for row in ladder.values():
        row["beam"]["unique"]["rates"]=[.5,.9,1.]
        row["data"]["g6"]["false"]=[112]
    result=score.summarize(ladder,"spot")["checks"]
    assert not result["win"] and not result["frontier"] and not result["guard"]
