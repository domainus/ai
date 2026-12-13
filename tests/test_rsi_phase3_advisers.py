"""Public paired logic. No model or experiment output needed."""
from dataclasses import replace
import numpy as np
import pytest

from research.llm_rsi.phase3 import advisers as a, adviser_editor as ed


def test_program_and_calibration_limits():
    for bad in ("D1D2", "A3B4", "S0D2", "123"):
        with pytest.raises(ValueError):
            a.edit(a.START, bad)
    assert a.edit(a.START, "D5S6") == "56365455"
    school = a.lessons(123, 24)
    w, r = a.run(a.START, school)
    assert (r[:24, :, 1] == 1).all()
    assert (r[24:, :, 1] == 0).all()
    assert np.array_equal(r[:12, :, 0], np.broadcast_to(np.arange(12)[:, None], (12, 24)))
    assert (r[:24, :, 2] == -1).all()
    # Reversing the hidden direction cannot affect the choice or labels of checks.
    flipped, other = a.run(a.START, replace(school, target=-school.target))
    assert np.array_equal(r[:24], other[:24])
    np.testing.assert_array_equal(w, -flipped)


def test_all_backward_sources_can_be_corrected():
    e = a.lessons(405, 8)
    forward = replace(e, quality=np.ones_like(e.quality))
    x, r = a.run(a.RACE, forward)
    y, s = a.run(a.RACE, replace(e, quality=-forward.quality))
    assert (r[:, :, 1].sum(0) == 6).all()
    assert (r[:, :, 0] == 0).all()
    np.testing.assert_array_equal(r[..., :3], s[..., :3])
    np.testing.assert_array_equal(r[..., 3], -s[..., 3])
    np.testing.assert_array_equal(x, y)


def test_string_change_can_be_ineffective():
    # At Start's price no adviser gets a third check before the cap.
    alias = a.edit(a.START, "S8E4")
    assert alias != a.START
    for rows in (a.lessons(207, 16), a.contests(208, np.tile(np.arange(7), (16, 1)))):
        before, trace = a.run(a.START, rows)
        after, again = a.run(alias, rows)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(trace, again)


def test_election_responds_only_to_order():
    u = np.tile([.1, .23, .23, .1, .23, .99, -.6], (8, 1))
    k = a.contests(102, u)
    v = np.sign(u)*np.abs(u)**3
    y, trace = a.run(a.RACE, k)
    z, again = a.run(a.RACE, replace(k, target=v))
    np.testing.assert_array_equal(again, trace)
    np.testing.assert_array_equal(y, z)
    assert set(np.unique(trace[..., -1])) == {-1, 1}


def test_control_keeps_revising_with_frozen_judge(monkeypatch):
    class Writer:
        def draft(self, key, g, base, lessons):
            return dict(raw=["D5S6|", "C4E3|", "D4R6|", "E8P8|", "D4S7|", "S5P9|"], seconds=0.)
    monkeypatch.setattr(ed, "DEV", 3)
    monkeypatch.setattr(ed, "assess", lambda code, s: (int(code[1])/10., 4.))
    monkeypatch.setattr(ed, "judge", lambda c, v, k: (np.eye(len(v))[1], np.zeros(1)))
    log, _ = ed.learn(901, Writer())
    for g, row in enumerate(log["self"]):
        assert row["grader"] == row["slate"][0]
        assert log["static"][g]["grader"] == a.START
        assert log["first"][g]["grader"] == (log["first"][0]["code"] if g else a.START)
        assert log["static"][g]["code"] != a.START
        assert log["strong"][g]["code"] == a.START
