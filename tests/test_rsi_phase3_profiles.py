"""State-only transfer, fresh student, solver caps and planted-label firewall."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from research.llm_rsi.phase3 import (
    dialect_law as law, dialects, profile_batch as pb, profile_bp as bp,
    profile_rule as pr, profile_school as school, profile_trial as trial,
)


def pair(k=859):
    return pb.one_school(k,dialects.rotation(381,5),8,3,8,6)


def test_scalar_messages_exclusion_and_held_map():
    x,y=pair()
    p=x.evidence(x.ratio,6)
    assert np.allclose(p.sum(1),x.b)
    c=x.summary(p)
    u=x.transfer(c)
    for i,e in enumerate(x.pairs):
        assert np.allclose(c[i],bp.soft(e.new,bp.log_ratio(e.new),6))
        mat=sum(e.add(z) for j,(e,z) in enumerate(zip(x.pairs,c)) if j!=i)
        assert np.allclose(u[i],law.partial(mat))
    # A held rotation must never borrow information from other test problems.
    fixed=dialects.rotation(188,5)
    z,_=pr.trajectory(x,school.START,fixed)
    for i,e in enumerate(x.pairs):
        a,_=pr.trajectory(pb.School([e]),school.START,fixed)
        assert np.allclose(a[0],z[i])


def test_ridge_direct_normal_equations_and_empty():
    p,y=pair()
    _,states=pr.trajectory(p,school.START)
    take=np.array([0,0,1,1,0,1],bool)
    y[~take]=-1
    lessons=pr.examples(p,states,y,take)
    code=("LX","TD","HQ")
    fit=pr.fit(code,lessons)
    design=np.concatenate([pr.columns((x,g),code) for x,g,_ in lessons]).reshape(-1,9)
    target=np.concatenate([y.ravel() for _,_,y in lessons])
    aa=np.vstack([design,np.eye(9)*(.005*len(target))**.5])
    assert np.allclose(fit.weight,np.linalg.lstsq(aa,np.r_[target,np.zeros(9)],rcond=None)[0])
    assert pr.fit(code,pr.examples(p,states,y,~np.ones(6,bool))).key()==school.START.key()
    with pytest.raises(ValueError):
        pr.examples(p,states,y,np.ones(6,bool))


def test_checked_ignores_plants_and_full_ignores_verdicts():
    x,y=pair()
    rows=[school.attempts(((x,None),school.START))]
    cleaned=school.targets(rows,[(x,None)],"checked")
    assert all(len(z)==int(rows[0][2][:,0].sum()) for _,_,z in cleaned)
    p,w,work=rows[0]
    full=school.targets([(p,None,None)],[(x,y)],"ceiling")
    for _,_,z in full:
        assert len(z)==x.n
    full2=school.targets([(p,w,work)],[(x,y)],"ceiling")
    assert pr.fit((),full).key()==pr.fit((),full2).key()
    assert np.all(work[:,1]<=2*x.b)
    with pytest.raises(ValueError):
        school.targets(rows,[(x,y)],"oops")


def test_rebuild_and_trigger(monkeypatch):
    # Small standalone public fixture, no registered trajectory or evaluation.
    monkeypatch.setattr(school,"school",lambda k,m: pair(k))
    traces=[dict(raw=["LX|","TM|","CD|","CD|","HN|","PF|"])]*7
    with ThreadPoolExecutor(2) as pool:
        record,rules=trial.pack(pool,8725,traces)
    for mode in school.MODES:
        key=mode+"/"
        rows=[h["updates"] for h in record["history"]]
        assert all(u[key+"static"]["teacher"]==school.START.key() for u in rows)
        assert all(u[key+"first"]["teacher"]==rows[0][key+"first"]["proposal"] for u in rows[1:])
        assert all(u[key+"self"]["teacher"]==u[key+"self"]["old"] for u in rows)
        for u in rows:
            for info in u.values():
                assert info["installed"]==info["proposal" if info["after"]>info["before"] else "old"]
        child=record["labels"]["rebuild/"+key+"G6"]
        assert rules[child].program==school.program(traces[-1])
    with pytest.raises(ValueError):
        school.program({"raw":["LZ|"]*6})
