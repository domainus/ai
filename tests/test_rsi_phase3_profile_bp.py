"""Static profile learner and public archive checks."""
import json

import numpy as np

from research.llm_rsi.phase3 import dialects as d, dialect_screen as s, profile_bp as bp
from research.llm_rsi.phase3.domain import HERE
from research.llm_rsi.phase3.pilot import digest, measure


def test_row_likelihood_and_conservation():
    for b,r,m in ((7,4,2),(7,4,8),(12,4,10)):
        t,p=d.example(b*m,np.ones(5),b,r,m)
        v,q=bp.moments(t.x)
        a=t.x.astype(float)
        projection=np.eye(len(a))-a@np.linalg.pinv(a)
        assert np.allclose(v,np.linalg.pinv(a.T)@np.ones(a.shape[1]))
        assert np.allclose(q,projection.diagonal())
        assert np.allclose(projection[:,p].sum(1),np.isin(np.arange(len(a)),p)-v)
        def ll(j):
            var=np.maximum(np.diag(projection)+(j-v)**2*4/5,1e-9)
            return -.5*(np.log(var)*5+(t.z**2).sum(1)/var)
        field=bp.log_ratio(t)
        assert np.allclose(field,ll(1)-ll(0),atol=1e-5)
        mass=bp.support(t.x,field)
        assert np.isclose(mass.sum(),b) and (mass>=0).all() and (mass<=1+1e-10).all()


def test_panel_ledger():
    lesson,raw,soft=[json.loads((HERE/f'dialects-{k}7501.json').read_bytes())
                     for k in ("","counts-","bp-")]
    assert digest(lesson)==raw["lock"] and digest(raw)==soft["original"]
    assert s.report(raw["rows"])==raw["summary"]
    for k,v in soft["summary"].items():
        assert measure([r[k][0] for r in soft["rows"]],s.RUNGS)==v["passes"]
    for l in lesson["schools"]:
        assert l["maps"]["self"][0]==s.ZERO.tolist()
        for name in ("self","static","first"):
            assert l["outcomes"][name][:6]==l["outcomes"]["static"][:6]
        assert l["outcomes"]["self"][:12]==l["outcomes"]["first"][:12]
    assert raw["summary"]["self"]==raw["summary"]["G6"]
