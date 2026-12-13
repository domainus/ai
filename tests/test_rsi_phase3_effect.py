import numpy as np

from research.llm_rsi.phase3 import effect_fit as fit, effect_panel as panel
from research.llm_rsi.phase3 import breed_contrast as contrast, tutor_effect as op


def test_linear_rule_and_ties():
    x=op.interventions(311,4,15,5)
    y=np.random.default_rng(314).integers(0,7,(4,69))/6
    expected=contrast.predict(x,y)
    result=op.run(x,y,op.rules())
    assert np.allclose(result[:,0],op.standardize(expected[1]))
    assert np.allclose(result[:,1],op.standardize(expected[0]))
    assert not op.matrix(x,np.zeros_like(y)).any()
    rng=np.random.default_rng(17)
    perm=rng.permutation(69)
    assert np.allclose(op.matrix(x,y),op.matrix(x[:,perm],y[:,perm]))
    assert np.flatnonzero(op.top(np.zeros(12),2)).tolist()==[0,1]
    for label in ("G3V","S1P","B4Q"):
        assert np.all(op.compile_program(("-1"+label)*3+"|")==3*np.eye(op.WIDTH)[op.column(label)])


def test_donor_menus_and_nested_controls():
    shelves=[op.source(x) for x in ("builder","school","exam")]
    assert all(q.shape==(48,op.WIDTH) for q in shelves)
    assert np.unique(np.concatenate(shelves),axis=0).shape[0]==144
    for menu in shelves:
        assert (menu.sum(1)>=0).all() and ((menu!=0).sum(1)==3).all()
    t=fit.start(1002)
    for o in fit.JOBS:
        t["y"][o].append(np.linspace(0,1,69))
    t["x"].append(op.interventions(8,1,48,8)[0])
    rules=np.random.default_rng(111).normal(size=(53,48))
    teachers={o:rules for o in fit.JOBS}
    props=fit.offers(t,"edit",teachers,t["zero"],4)
    assert tuple(props)==fit.ARMS+fit.SWAPS
    for n in ("old","first_swap","peer","objective"):
        assert np.array_equal(props["live"],props[n])
    assert np.array_equal(props["pick"],t["x"][0][-1])


def test_trial_is_shared_and_feedback_separate():
    a,b=op.source("builder"),op.source("school")
    x=op.interventions(651,1,48,8,m=3)[0]
    for mode in fit.LEVELS:
        score=panel.trial(2,5,a,b,mode,cases=2,size=4)
        together=score(np.vstack([x,x[::-1]]))
        for row in together.values():
            assert np.array_equal(row,row[::-1])
        assert not np.array_equal(*together.values())
        pupil,book=panel.student(1,b,32,8,3,5,a,mode)
        assert np.array_equal(pupil.x[0],panel.starting(1,32,8))
        assert len(book)==32 and (pupil.revise(x).sum(1)==8).all()
