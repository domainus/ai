from itertools import product

import numpy as np

from research.llm_rsi.phase3 import breed as op, breed_inner as inner, breed_outer as outer
from research.llm_rsi.phase3 import breed_sql as sql


def test_proposals_and_scores():
    book,other = outer.books()
    assert book.shape==other.shape==(24,3,9)
    assert len(set(outer.GRID))==78
    assert not np.array_equal(book[:16],other[:16])
    s = sql.shop(122,12,4,5,3)
    assert all(set(a).isdisjoint(b) for a,b in zip(s.practice,s.client))
    ans = sql.choose(s.start,s.cost)[None,:,None]
    assert np.all(np.bitwise_count(ans)==s.cost)
    assert int(sql.choose(np.zeros((1,64)),7)[0])==127
    assert int(sql.choose(np.arange(64.)[None],1)[0])==1<<63
    actual = sql.rate(ans,s.client,s.test_errors)
    for i in range(3):
        count = sum(all(((int(ans[0,i,0])>>j)&1) or not ((int(err)>>j)&1)
                        for j in range(s.n) if (int(x)>>j)&1)
                    for x in s.client[i] for err in s.test_errors[i])
        assert actual[0,i,0]==count/(s.test_errors.shape[1]*s.client.shape[1])
    complete = np.tile(np.arange(2**s.n,dtype=np.uint64),(3,1))
    assert np.array_equal(sql.rate(ans,s.client),sql.rate(ans,s.client,complete))


def test_rank_vote_and_fit():
    # Tied cells carry equal weight, signs reverse on exchange of antithetic pairs.
    a = np.array(list(product(range(3),repeat=5)),float)
    x = op.priorities(a)
    assert np.array_equal(x,-op.priorities(a[:,[0,3,4,1,2]]))
    assert not op.priorities(np.ones((1,13))).any()
    assert np.array_equal(x[:,0],a[:,1:3]-a[:,3:])
    assert np.array_equal(x[:,-1],np.sign(x[:,0]))
    z = np.array([[[1,0],[0,1]]],float)
    state = op.initial(np.zeros((1,2)))
    controls,c = op.propose(state,op.static("E431")[None],z,False)
    assert np.array_equal(c[0],[[0,0],[1,0],[0,1],[-1,0],[0,-1]])
    p = op.fit(state,controls,z,np.array([[0,5,5,1,0.]]))
    assert not p.stall[0] and np.allclose(p.x,[[1.,1.]])


def test_population_replay_and_recombination():
    book,_ = outer.books()
    x = outer.home(121,24)
    a = np.stack([op.static(h) for h in ("G431","E131")])
    p = outer.perturb(121,1,24)
    b = sql.shop(121,12,4,3,3,rounds=2)
    j = sql.shop(122,12,4,3,3,rounds=2)
    for mode in ("strong","blind"):
        state = op.initial(np.repeat(x,2,0))
        q,t = outer.edit((b,j),state,a,p,False,book,mode,radii=1.)
        assert t[0]["fitness"][:13]==t[1]["fitness"][:13]
        for i,entry in enumerate(t):
            assert entry["kept"]==(entry["jury"][1]>entry["jury"][0])
            assert np.array_equal(q.x[i],entry["offer"] if entry["kept"] else state.x[i])
        ans,fitness,trace = inner.run(b,a,mode,True)
        tests = np.concatenate([row[0] for row in trace],axis=2)
        scores = np.concatenate([row[1] for row in trace],axis=2)
        assert np.array_equal(fitness,scores.max(2))
        assert np.array_equal(ans,np.take_along_axis(tests,scores.argmax(2,keepdims=True),2)[:,:,0])
        assert all(np.array_equal(u,v) for u,v in zip(inner.run(b,a,mode)[:2],(ans,fitness)))
