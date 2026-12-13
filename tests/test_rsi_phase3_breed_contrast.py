from itertools import combinations

import numpy as np

from research.llm_rsi.phase3 import breed_contrast as c, breed_sql as sql


def test_signed_contrast():
    assert c.verify()==204
    n,b = 9,4
    z = np.zeros((1,126,n),bool)
    for row,subset in zip(z[0],combinations(range(n),b),strict=True):
        row[list(subset)] = 1
    inc = np.array([[1,1,1,0,0,0,0,0,0],
                    [1,1,0,1,0,0,0,0,0],
                    [1,0,0,0,1,1,0,0,0]],bool)
    y = sql.rate(sql.mask(z)[None],sql.mask(inc)[None])[0]
    frequency = inc.mean(0)
    a,beta = c.predict(z,y)
    assert np.allclose(a[0]/126,float(c.slope(n,b,3))*(frequency-frequency.mean()))
    assert np.allclose(np.corrcoef(a[0],beta[0]),1.)


def test_holdout_does_not_change_estimator():
    from dataclasses import replace
    s = sql.shop(4,20,4,8,4)
    decoy = replace(s,client=s.practice,test_errors=~s.fit_errors)
    for mode in ("strong","blind"):
        a,f = c.solve(s,mode,33)
        assert np.array_equal(a,c.solve(decoy,mode,33)[0])
        assert (np.bitwise_count(a)==8).all()
        assert np.array_equal(f,sql.rate(a[...,None],s.practice,
                                       s.fit_errors if mode=="blind" else None)[...,0])
