import numpy as np
import torch

from research.llm_rsi.phase3 import credit_step as cs, reflex as r

CODE = ("GE", "SH", "AX", "WE", "DO", "RT", "MC", "GP")


def test_nested_derivative_in_both_regimes():
    task = cs.episode(40201, 2, 3, 4)
    teacher = torch.linspace(-.03, .08, len(CODE), dtype=r.DTYPE)
    vector = torch.arange(len(CODE), dtype=r.DTYPE)-3.
    vector = r.unit(vector)
    for mode in ("blind", "strong"):
        g = cs.proposal(CODE, teacher, task, mode)
        lo = cs.exam(CODE, teacher-1e-6*vector, task, mode)
        hi = cs.exam(CODE, teacher+1e-6*vector, task, mode)
        np.testing.assert_allclose(float(g@vector), (lo-hi)*len(task.start)/2e-6,
                                   atol=3e-7, rtol=5e-5)


def test_same_optimizer_and_cohort_isolation():
    task = cs.episode(4289, 4, 3, 5)
    zero = torch.zeros(len(CODE), dtype=r.DTYPE)
    w = cs.teach(CODE, zero, task, "blind")
    assert torch.equal(w, cs.teach(CODE, "start", task, "blind"))
    assert not torch.allclose(w, cs.teach(CODE, zero, task, "blind", swap=True))
    slice_ = lambda d: r.Batch(*(x[:2] for x in vars(d).values()))
    small = cs.Episode(task.start[:2], tuple(map(slice_, task.practice)), slice_(task.grade))
    torch.testing.assert_close(w[:2], cs.teach(CODE, zero, small, "blind"))
    for data in (*task.practice, task.grade):
        data.target.neg_()
    assert torch.equal(w, cs.teach(CODE, zero, task, "blind"))


def test_with_no_offset_recovers_old_update():
    data = cs.cohorts(230, 4, 3)
    params = torch.linspace(-.06, .02, len(cs.STUDENT), dtype=r.DTYPE)
    z = torch.cat((params, torch.zeros(1, dtype=r.DTYPE)))
    expected = r.solver(cs.STUDENT, params, data)
    torch.testing.assert_close(cs.fit(z.expand(4, -1), data), expected)
