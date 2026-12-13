from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from research.llm_rsi.phase3 import advice, instruction as r, plan_test as p, proof_tape as t


def example():
    rng = np.random.default_rng(979)
    data = rng.normal(size=(2, 136, len(t.FEATURES)))
    data[:, :, 0] += 22
    data[0, :, 1] = 3
    costs = rng.integers(1, 12, (2, 16, 136))
    return t.prepare(data, costs)


RULE = ("HEQX3", "TESH2", "VPNW1", "ECHT4", "CPME4", "NSLT2")


def test_sequential_credits_and_query_restriction():
    a = example()
    for cap in (3, 7):
        w, offers = r.learn(a, RULE, cap)
        mask = np.zeros_like(a.y, bool)
        for j in range(6):
            mask[np.arange(len(w))[:, None], 4*j+offers[:, j]] = True
        assert (mask.sum(axis=1) == 12).all()
        other = replace(a, y=np.where(mask, a.y, 99), costs=None, target=None)
        assert np.array_equal(r.learn(other, RULE, cap)[0], w)
        clipped = replace(a, y=np.minimum(a.y, cap+1))
        assert np.array_equal(r.learn(clipped, RULE, cap)[0], w)
        for bad in (np.full((len(w), 2), -1), np.zeros((len(w), 2), int)):
            with pytest.raises(ValueError):
                a.query(0, bad, cap)
    assert not a.x[:16, :, 1].any()


def test_residual_and_ordered_influence():
    a = example()
    initial = np.zeros_like(a.scale)
    initial[:, 0] = a.scale[:, 0]/6
    w = initial.copy()
    for j, word in enumerate(RULE):
        ij, z, v = r.choose(a.x[:, j*4:j*4+4], initial, word)
        y = a.query(j, ij, 7)
        d = y[:, 0]-y[:, 1]
        e = d-(z*w).sum(axis=1)
        w += v*e[:, None]
        assert np.allclose(d-(z*w).sum(axis=1), e*(1-(z*v).sum(axis=1)))
        assert np.all((z*v).sum(axis=1) < 1)
        if j == 0:
            affect = v.copy()
        else:
            affect -= v*(affect*z).sum(axis=1)[:, None]
    result, plan = r.learn(a, RULE, 7, plan=True)
    assert np.array_equal(w, result)
    original = replace(a, y=np.minimum(a.y, 8))
    altered = original.y.copy()
    altered[np.arange(len(w)), plan[:, 0, 0]] -= 1
    other, fixed = r.learn(replace(a, y=altered), RULE, 7, plan=True)
    assert np.array_equal(plan, fixed) and np.allclose(w-other, affect)
    assert (plan != r.learn(a, RULE, 7)[1]).any()


def test_actual_work_and_client_order():
    a = example()
    rank, _ = r.rank(a, RULE, 3)
    flags, _ = p.supplies(rank, a.costs, 7)
    for i, (batch, costs) in enumerate(zip(rank, a.costs)):
        for j, (row, bill) in enumerate(zip(batch, costs)):
            cash, got = 7, set()
            for k in sorted(range(4), key=lambda k: row[k]):
                if cash < bill[k]:
                    break
                cash -= bill[k]
                got.add(k)
            want = [k in got and l in got for k, l in combinations(range(4), 2)]
            assert list(flags[i, j]) == want
    summary, _ = p.assess(a, 3, RULE, "live")
    assert summary["hits"] == int(flags.sum())
    counts = flags.reshape(2, 16, 4, 7, 6).mean(axis=(0, 1, 2, 4))
    assert np.allclose(summary["passes"]["1"]["rung"], counts)


def test_controls_share_the_first_edit():
    a = example()
    offers = [RULE]*6
    tracks = [p.fit(a, 7, offers, key) for key in ("live", "static", "first")]
    assert tracks[0][0] == tracks[1][0] == tracks[2][0]
    assert all(row["ref"] == r.START for row in tracks[1])
    assert all(row["ref"][1:] == r.START[1:] for row in tracks[2])
    assert all(x["recipe"] == y["ref"] for x, y in zip(tracks[0], tracks[0][1:]))
    with pytest.raises(ValueError):
        r.decode("NNHX2")


def test_no_label_preselection_and_units():
    a = example()
    w = replace(a, y=np.ones_like(a.y))
    score, pairs = advice.unpriced(w, RULE, 7)
    _, other = advice.unpriced(a, RULE, 3)
    assert np.array_equal(pairs, other)
    assert np.array_equal(pairs, r.learn(w, RULE, 7)[1])
    assert np.allclose(score+w.center[:, None, None, 0]/6, r.rank(w, RULE, 7)[0])
    size = np.full_like(a.target, 0)
    fake = replace(a, target=size, center=np.full_like(a.center, 24))
    assert p.assess(fake, 3, r.START, "pool")[0]["forecast"] == 1/6


def test_public_evidence_replay_and_limits():
    import json
    from research.llm_rsi.phase3.domain import HERE
    record = json.loads((HERE/"instruction-6501.json").read_bytes())
    limit = advice.ceiling(advice.load(record["transfer"]))
    assert limit["hindsight"] == 8436 < limit["vertex"]["8"]
    assert limit["thresholds"] == {"3": [89, 159], "7": [207, 370]}
