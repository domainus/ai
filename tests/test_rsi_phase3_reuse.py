import numpy as np

from research.llm_rsi.phase3 import reuse as r


def synthetic():
    rng = np.random.default_rng(63)
    return {k:rng.normal(size=shape) for k,shape in [
        ("scout",(384,32,8)),("strong",(384,8)),("jury",(384,32,8))]}


def test_shared_rule_invariant_and_blind():
    d = synthetic()
    a = d["scout"][...,r.FIRST]
    terms = ["PU","AR","LQ"]
    x = r.basis(a,terms)
    np.testing.assert_allclose(r.basis(a*3+17,terms),x,atol=1.e-12)
    y = r.payoff(d,"blind")
    d["strong"][:] = np.nan
    np.testing.assert_array_equal(r.payoff(d,"blind"),y)
    d["scout"][...,r.OPTIONS] = np.nan
    np.testing.assert_array_equal(r.features(d,terms),x)


def test_apply_only_selected_and_tie():
    data = synthetic()
    w = np.zeros((1,5))
    k = r.propose(r.features(data,[]),w)
    assert np.all(k==0)
    d = data["scout"].mean(1)
    d[:,r.OPTIONS[1:]] = np.nan
    assert np.array_equal(r.observe(d,k),r.best(d,(0,3,5,7)))
    assert not np.any(r.observe(np.zeros_like(d),k))


def test_shared_teacher_equal_until_first_intervention():
    data = synthetic()
    terms = ["ZZ","AP","EL","GC","RT"]
    for h in r.train(data,"strong",terms)["history"]:
        assert h[0]["Live"]==h[0]["Frozen"]==h[0]["Cross"]==h[0]["First"]
        assert h[1]["Live"]==h[1]["First"]==h[1]["Fork1"]
        assert h[0]["Live"]["extra"]==5
        for row in h:
            assert row["Live"]["scores"][:3]==row["Fork0"]["scores"][:3]
            assert row["Swap"]["scores"][:3]==row["Fork1"]["scores"][:3]
            for value in row.values():
                scales = (*r.FIRST,value["extra"])
                assert value["chosen"]==min(k for k,v in zip(scales,value["scores"])
                                            if v==max(value["scores"]))
    for key in r.KEYS:
        np.testing.assert_array_equal(np.sort(r.order(key).ravel()),np.arange(384))
