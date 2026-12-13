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


def test_choices_and_public_screen(monkeypatch):
    from research.llm_rsi.phase3 import effect_reset as r,effect_score
    import json
    monkeypatch.setattr(r,"KEY",1540)
    fit_data=json.loads(fit.LOCK.read_bytes())["trajectories"]["strong"]
    lookup,menu=r.programs(fit_data)
    for k in lookup:
        for goal in fit.JOBS:
            for g,step in enumerate(fit_data[k]["steps"],1):
                assert fit.agenda(menu[lookup[k][goal]["g"+str(g)]])==step[goal]["live"]["program"]
    monkeypatch.setattr(r,"COUNT",2)
    monkeypatch.setattr(r,"LADDER",(3,7))
    for mode in fit.LEVELS:
        x=r.measure(fit_data,mode)
        assert (np.array(x["recipients"]).shape==(2,len(menu)+1,12))
        for label in r.JOBS:
            result=effect_score.score(x,label)
            stats=result["stats"]
            assert stats["direct"]["g0"]==stats["edit"]["g0"]
            assert all(stats["direct"]["fixed_"+n]==stats["edit"]["fixed_"+n] for n in op.HAND)
            assert ("unedited" in stats["direct"])==(label=="recipient")
            assert len(result["gate"]["swaps"])==4
            assert len(result["gate"]["gains"])==6


def test_oracle_over_reached_edits():
    from fractions import Fraction
    from itertools import product
    from math import comb
    from research.llm_rsi.phase3 import effect_bound as bound
    raw=np.random.default_rng(11).integers(0,17,(3,2,4,3))
    for k in (1,4,16):
        def score(path):
            return sum(1-Fraction(comb(16-int(x),k),comb(16,k))
                       for j,a in enumerate(path) for x in raw[a,:,j,:].flat)/24
        _,upper=bound.envelope(raw,k)
        assert upper==max(score(p) for p in product(range(3),repeat=4))


def test_recipient_size_and_action_replay(monkeypatch):
    from research.llm_rsi.phase3 import effect_repair as fix
    from research.llm_rsi.phase3.domain import seed
    monkeypatch.setattr(fix.r,"KEY",1709)
    teacher=np.vstack([op.source("builder"),op.rules()])
    for mode in fit.LEVELS:
        old,old_book=panel.student(seed("recipient",1709,0),op.source("exam"),48,12,16,6,teacher,mode)
        replica,previous,small=fix.recipient(0,mode,teacher,36,14)
        planned,new,s=fix.recipient(0,mode,teacher)
        assert np.array_equal(old_book,previous) and np.array_equal(previous,new)
        assert np.array_equal(old.x,planned.x) and np.array_equal(old.y,replica.y)
        assert np.array_equal(old.learner,replica.learner) and not np.array_equal(old.y,planned.y)
        assert (small.n,small.cost)==(36,14)
        assert (s.n,s.cost,s.start.shape)==(40,16,(16,40))


def test_simultaneous_recipient_holdout():
    from research.llm_rsi.phase3 import effect_cross as c
    from fractions import Fraction
    raw=np.random.default_rng(91).integers(0,17,(5,3,7,4))
    for k in (1,4,16):
        scale=c.comb(16,k)
        tab=[scale-c.comb(16-h,k) for h in range(17)]
        for flexible in (False,True):
            wins=0
            for i in range(7):
                for d in range(3):
                    def criterion(a):
                        return sum(tab[h] for e in ([d] if flexible else range(3))
                                   for j in range(7) if j!=i for h in raw[a,e,j])
                    idx=max(range(5),key=criterion)
                    wins+=sum(tab[h] for h in raw[idx,d,i])
            assert c.holdout(raw,k,flexible)==Fraction(wins,scale*7*3*4)
