import numpy as np

from research.llm_rsi.phase3 import belief, curator as c, network


def test_two_site_messages_are_exact():
    rng = np.random.default_rng(91)
    for m in (3,24,64):
        masks = network.draw(rng, rng.integers(m,size=(7,2)), m, .5)
        scores = rng.normal(size=(7,2,m))
        dense = belief.unpack(masks)
        for i in range(7):
            for a in range(m):
                for b in range(m):
                    assert dense[i,0,1,a,b]==((int(masks[i,0,a,1])>>b)&1)
                    assert dense[i,0,1,a,b]==dense[i,1,0,b,a]
        pair = dense[:,0,1]*np.exp(scores[:,0,:,None]+scores[:,1,None,:])
        marginal = np.stack([pair.sum(2),pair.sum(1)],axis=1)
        belief_mass = np.exp(belief.beliefs(masks,scores,passes=1,damping=1))
        def norm(x):
            return x/x.sum(2,keepdims=True)
        np.testing.assert_allclose(norm(belief_mass), norm(marginal), atol=1e-6)


def test_same_solver_and_certificate():
    lab, _, _ = c.exercises(3,c.law(2),n=16,sites=8,width=10)
    expected, cost = lab.collect(c.START)
    score = belief.views(lab, c.START)
    path, used = belief.search(lab.graph, score)
    np.testing.assert_array_equal(path[:,0], expected)
    np.testing.assert_array_equal(used[:,0], cost)
    path, used = belief.search(lab.graph, belief.beliefs(lab.graph,score),gap=True)
    assert (used<=c.CAP).all()
    assert np.array_equal(path[:,:,0]>=0, network.approved(lab.graph,path))
