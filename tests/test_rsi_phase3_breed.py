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


def test_independent_restarts_and_sqlite():
    from research.llm_rsi.phase3 import breed_reset as r
    s,h,d = r.restart(25,5)
    assert len(set(h.tolist()))==2
    assert len(set(d.tolist()))==2*r.TRIES
    assert all((panel[:16]==panel[0]).all() and (panel[16:]==panel[16]).all()
               for panel in (s.practice,s.client))
    p = np.stack([op.static("G431"),op.static("G431")])
    a,b,c,e = r.exam(s,h,d,p,"blind",541)
    assert np.array_equal(a[0],a[1]) and a.shape==(2,2,32)
    assert all(np.all((x>=0)&(x<=1)) for x in [b,c,e])
    assert np.all(e<=c)
    chosen = sql.choose(s.start[0:1],s.cost)[0]
    for j in s.client[0]:
        assert r.execute(s,chosen,h[0],d[0],j,100)==(j&~chosen&(h[0]^d[0])==0)


def test_breed_ladder_and_gates():
    from research.llm_rsi.phase3 import breed_gate as gate
    r = gate.r
    m = 8*32
    row = dict(hits="".join(c*m for c in "g98100"),practice=.7,forecast=.65,certified=.05)
    scores = gate.aggregate([dict(test=row)],"test")
    assert scores["rung"]==[1,9/16,.5,1/16,0,0] and scores["d"]==4
    assert np.allclose(gate.rates(np.array([0,1,16])),[[0,1/16,1],[0,.25,1],[0,1,1]])
    names = [*r.G,*r.PATHS,*r.DIRECT,"unedited",
             *(x+str(g) for x in r.fit.SWAPS for g in range(3,7))]
    table = {n:dict(p=[.25,.5,1.],d=2,gap=0.) for n in names}
    for g in range(1,7):
        table[r.G[g]] = dict(p=[.25+g/64,.65,1.],d=3,gap=0.)
    assert gate.screen(table,True)["passed"]
    for g in range(3,6):
        table["origin_mix"+str(g)] = table[r.G[g]]
    assert not gate.screen(table,True)["passed"]
    assert gate.screen(table,False)["passed"]
    table["grid"] = table["g6"]
    assert not gate.screen(table,False)["passed"]
