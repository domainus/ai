import numpy as np

from research.llm_rsi.phase3 import contrast as c, contrast_static as s


def test_positive_profile_and_tape():
    rng = np.random.default_rng(345)
    y, p = rng.normal(size=(2,16,48))
    a = s.amplitudes(y, p)
    assert (a>=0).all()
    for t in (.1, .001, -.05):
        assert (((a*p-y)**2).sum(1)<=((np.maximum(0,a+t)*p-y)**2).sum(1)+1.e-12).all()
    x, sheet, _ = s.gather(5, c.TRAIN, c.law(21))
    world = c.classroom((s.fit.KEY,0,"fit"),c.law(21))
    for name, feature in x.items():
        np.testing.assert_array_equal(feature, world.quiz[name])
    np.testing.assert_array_equal(sheet, world.teach({})[0])


def test_joint_fit_recovers_when_noiseless():
    rng = np.random.default_rng(23)
    fields = {"A":rng.normal(size=(40,32,6)).astype(np.float32)}
    initial = {"A":np.zeros(6)}
    truth = {"A":c.unit(rng.normal(size=6))}
    y = c.field(fields,truth)*rng.uniform(.25,1.,(40,1))
    program, losses = s.fit_joint(fields,y,initial)
    assert (np.diff(losses)<0).all()
    assert abs(program["A"]-truth["A"]).max()<.0001
    assert losses[-1]<=6*s.SIGMA2  # exact objective at the true unit vector


def test_budgets():
    for n in s.LENGTHS:
        a,b = s.BUDGET*(c.READS+1)//(n+1),s.BUDGET*c.READS//n
        assert a*(n+1)==3456 and b<=a
        assert b*n<=2880 and b*(n*c.D+c.SOURCES)<=s.BUDGET*(c.READS*c.D+c.SOURCES)
