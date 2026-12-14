import itertools as it

import numpy as np
import pytest

from research.llm_rsi.phase3 import and_word as gates, wrap as w, wrap_teach as t
from research.llm_rsi.phase3 import wrap_train as tr, wrap_trial as rpt


def test_every_prefix_against_positive_controls():
    for n in (6, 8, 14):
        deck = w.series(n, 721, 5, 5, 5)
        runs = w.play(n, deck, t.HAND["duo"])
        for i, path in enumerate(runs.pick):
            prefix = []
            for j, pos in enumerate(path):
                passing = []
                for index, move in enumerate(deck[i, j]):
                    offer = [*prefix, move]
                    word = w.decode(n, offer)
                    assert len(word) == 4+8*len(offer)
                    clean = gates.check(n, j+3, word)
                    assert w.replay(n, offer) == clean
                    if clean:
                        passing.append(index)
                assert runs.info[i, j, 2] == len(passing)
                assert runs.info[i, j, :min(len(passing), 2)].tolist() == passing[:2]
                if pos < 0:
                    assert not passing
                    break
                assert pos in passing
                prefix.append(deck[i, j, pos])


def test_deterministic_compiler_and_online_prefix():
    decks = w.series(17, 10, 12, w.MAX, 32)
    np.testing.assert_array_equal(decks, w.series(17, 10, 12, w.MAX, 32))
    for sample in (0, 8):
        a = w.play(17, decks, t.G0, sample=sample, key=111)
        copied = decks.copy()
        copied[:, 4:] = decks[::-1, 4:]
        b = w.play(17, copied, t.G0, sample=sample, key=111)
        np.testing.assert_array_equal(a.pick[:, :4], b.pick[:, :4])
        np.testing.assert_array_equal(a.work[:, 3], sample*a.work[:, 1])
        np.testing.assert_array_equal(a.work[:, 0], (a.length+1).clip(max=w.MAX)*32)
    with pytest.raises(ValueError):
        bad = decks.copy()
        bad[0, 0, 0, 0] = 31
        w.play(17, bad, t.G0)


def test_teacher_changes_only_target():
    jobs = [t.offer(15, 222, 64, t.HAND["diag"])]
    x, y, _ = tr.teach(jobs, t.G0)
    z, u, _ = tr.teach(jobs, t.HAND["duo"])
    np.testing.assert_array_equal(x, z)
    assert np.any(y != u)
    terms = [(0, 0), (2, 13), (6, 5), (0, 23)]
    rule = t.fit(x, y, terms)
    # Include the cross-term corrections for centering a sibling contrast.
    def f(q):
        return q@rule[0] + np.sum((q@rule[1:])*q, axis=-1)
    v = (x-x.mean((0, 1)))/x.std((0, 1)).clip(.2)
    i, j = np.asarray(terms).T
    phi = np.concatenate((v, v[..., i]*v[..., j]), axis=-1)
    d = phi[:, 1]-phi[:, 0]
    b = np.linalg.lstsq(np.vstack([d, np.sqrt(.05*len(y))*np.eye(d.shape[1])]),
                        np.r_[y, np.zeros(d.shape[1])], rcond=None)[0]
    np.testing.assert_allclose(f(x[:, 1])-f(x[:, 0]), d@b, atol=1e-12)
    np.testing.assert_allclose(rule, t.fit(x[:, ::-1], -y, terms), atol=1e-12)


def test_paired_retries_and_aggregation():
    batch = rpt.decks(16, 234, jobs=2)
    assert batch.shape == (32, 12, 48, 8)
    stock = w.series(16, [234, "stock"], 2, 12, 96)
    for i, retry in enumerate(batch):
        for j, offers in enumerate(retry):
            assert set(map(bytes, offers)) <= set(map(bytes, stock[i//16, j]))
    data = rpt.assess([(16, batch)], t.G0)
    for k, rates in zip(rpt.ATTEMPTS, data["grid"]):
        lengths = np.array(data["by_width"][0]["length"]).reshape(-1, 16)
        best = [max(s) for row in lengths for s in it.combinations(row, k)]
        np.testing.assert_allclose(rates, (np.array(best)[:, None] >= rpt.LADDER).mean(0))
    assert rpt.paired(data, data)["delta"] == [0.]*3
    assert not rpt.screen(dict.fromkeys((*rpt.STATIC, *tr.STEPS), data))["passed"]
