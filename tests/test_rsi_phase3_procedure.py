"""Public fixtures for differentiable teacher updates and procedure-only reset."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from research.llm_rsi.phase3 import gradient_tape as gt, gradient_rule as rule
from research.llm_rsi.phase3 import procedure as p, procedure_editor as e, procedure_trial as trial

DRAFTS = dict(raw=["A+U-ML1|", "C+G+MS2|", "S-P+XL3|", "T+R+XS4|", "H+U+XS5|", "G-U+ML6|"])


def test_gate_credit_includes_all_later_steps():
    tape, objective = e.batch(927, "gradient", 4, 9)["blind"]
    start = p.start()
    cues, grad, _ = e.derivative(start, tape, objective)
    code = "C+H-ML1"
    current, = e.propose(start, [code], cues, grad)
    cues, grad, _ = e.derivative(current, tape, objective)
    second = "A+G-XS2"
    # Perturb only pass one. All credit must travel through the next five.
    b = torch.zeros_like(start.schedule)
    b[0, 7] = 1.
    slope = ((p.gate(second, cues)[..., None]*grad).sum(0)*b).sum().item()

    def value(z):
        return objective(p.teach(current.append(second, z*b), tape)).mean().item()

    assert abs(slope) > 1e-6
    assert slope == pytest.approx((value(1e-6)-value(-1e-6))/2e-6, abs=1e-6, rel=1e-4)


def test_rebuild_without_weights_and_match_individual_panel_fit():
    keys = [7813, 5842, 1487]
    tape = p.Tape.make(keys, 10)
    jury = p.judge(keys, "informed")
    cues, grad, _ = e.derivative(p.start(), tape, jury)
    actor, = e.propose(p.start(), ["C-G+ML2"], cues, grad)
    h = p.teach(actor, tape)
    payload = json.loads(json.dumps(actor.describe()))
    assert set(payload) == {"terms", "schedule"}
    new = p.Program.restore(payload)
    assert new.key() == actor.key()
    assert torch.equal(p.teach(new, tape), h)
    for i, k in enumerate(keys):
        other = p.Tape.make([k], 10)
        assert torch.allclose(p.teach(new, other)[0], h[i])
        first = p.collect(k, 10, "fit").edges()
        original = rule.candidates(first, p.P, p.VOTES, "self")[-1]
        assert np.allclose(trial.schedule(tape, False)[i], original)
    assert np.allclose(gt.transform(h.numpy()), p.walsh(h).numpy())


def test_interventions_agree_before_feedback():
    school = e.batch(7, "grad", 5, 9)
    jury = e.batch(7, "jury", 5, 11)
    for m in e.MODES:
        group = [e.contest(arm, p.start(), DRAFTS, school[m], jury[m])
                 for arm in ("self", "open", "flat")]
        assert group[0][1] == group[1][1] == group[2][1]
        parent = group[0][0].append("H+T-MS1", torch.full((6, 10), .01, dtype=p.DT))
        for arm in e.ARMS:
            _, record = e.contest(arm, parent, DRAFTS, school[m], jury[m], e.Adam())
            assert record["source"] == (p.start() if arm == "flat" else parent).key()
            assert record["pick"] == np.argmax(record["scores"])
    with pytest.raises(ValueError):
        e.decode(dict(raw=["R+R+MS1|"]*6))


def test_no_truth_in_blind_objective_and_sign_ambiguity():
    data = e.batch(2415, "shift", 3, 5)
    tape, check = data["blind"]
    assert set(vars(check)) == {"flags", "gram"}
    assert set(vars(tape)) == {"flags", "edges"}
    h = p.teach(p.start(), tape)
    assert torch.equal(check(h), check(-h))
    assert torch.equal(data["informed"][1](h), -data["informed"][1](-h))
    fixed = e.compress(p.start(), tape)
    assert torch.allclose(p.teach(fixed, tape), h)
