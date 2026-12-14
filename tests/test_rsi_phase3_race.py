from fractions import Fraction
from hashlib import sha256
import json
from math import gcd

import numpy as np
import pytest

from research.llm_rsi.phase3 import (race_bill as b, race_fit as f, race_grid as grid,
                                      race_latin as l, race_parts as p, race_program as u,
                                      race_read as r, race_roll as g)


def test_exact_stencils_and_matching_cyclic_lower_bounds():
    for q in range(2, 12):
        table = l.square(q, "cyclic")
        seen = l.rows(table)
        for d in range(1, q):
            # Query (0,0,d). Observed offsets (i,j,d-i-j) sum to d.
            m = q // gcd(d, q)
            h = [Fraction(0)]*q
            for j in range(m):
                h[j*d % q] = 1-Fraction(2, 3*m)-Fraction(2*(-j % m), m)
            assert max(abs(h[i]+h[j]+h[(d-k) % q]) for i, j, k in seen) == 1
            w = l.cycle(table, (0, 0, d))
            assert sum(w.values()) == 1
            assert sum(map(abs, w.values())) == 3*h[0] == 3-Fraction(2, m)
        l.audit(q, "cyclic")


def test_punctured_squares_and_partial_corners():
    for q in (3, 7, 15):
        assert l.audit(q, "punctured")["cycle"]["bias"] == pytest.approx(7/3)
    table = l.square(4, "cyclic")
    for x in np.ndindex(4, 4, 4):
        m = l.rows(table)
        matches = (m == x).sum(1)
        if matches.max() == 3:
            continue
        alt = m[matches == 2].sum(0)-2*np.array(x)
        if not (alt == m).all(1).any():
            assert np.abs(np.where(m == x, 7, np.where(m == alt, -5, 1)).sum(1)).max() <= 9
    with pytest.raises(ValueError):
        l.rows(np.zeros((4, 4), int))


def test_all_noise_mixtures_and_additive_reconstruction():
    binary = l.square(4, "binary")
    seen = l.rows(binary)
    matrix = (u.CROSS[:, :, None] == np.arange(4)).reshape(64, 12)
    least, local = l.map_to_all(binary)
    for bias, noise in [(0, 1), (.1, 1), (.45, 1), (.5, 1), (1, 0)]:
        t = l.mix(bias, noise)
        blend = t*least+(1-t)*local
        assert np.allclose(blend @ matrix[seen @ [16, 4, 1]], matrix)
        risk = (bias*np.abs(blend).sum(1))**2+noise**2*(blend*blend).sum(1)
        expected = bias**2*(2+.75*t)**2+noise**2*(5+3*(1-t)**2)/8
        assert risk.max() == pytest.approx(expected)
        assert (t == 0) == (bias*2 >= noise)


def test_full_recombination_is_blind_to_untested_rows():
    labels, tested = u.indices(np.random.default_rng(3), 6)
    rng = np.random.default_rng(21)
    scores = rng.random((6, 64, 4))
    observed = np.take_along_axis(scores, tested[:, :, None], 1)
    features = u.design(observed)
    selected = u.choose(features, labels, [u.G0, u.FIXED["add"]])
    least, _ = l.map_to_all(l.square(4, "cyclic"))
    at = np.arange(len(observed))
    assert (selected[:, 0] == tested[at, observed.mean(2).argmax(1)]).all()
    assert (selected[:, 1] == labels[at, (observed.mean(2) @ least.T).argmax(1)]).all()
    assert np.array_equal(grid.CROSS[u.MAPPING >= 0], u.OA)
    panel = f.Panel(features, labels, scores.mean(2))
    same = f.Panel(features, labels, -panel.future)
    assert np.array_equal(f.pick(panel, u.G0), f.pick(same, u.G0))


def test_replay_elections_prices_choices_and_restart_rates():
    for path in [p.pool.FILE, p.cases.FILE, f.FILE, b.FILE, g.FILE,
                 *(f.d.HERE/("race-"+name+".json")
                   for name in ("grid-9322", "parts-9324", "parts-9325"))]:
        for name, digest in json.loads(path.read_bytes())["sources"].items():
            assert sha256((f.d.HERE/name).read_bytes()).hexdigest() == digest
    votes = json.loads(f.FILE.read_bytes())
    book, rec = f.fit(p.read(p.FIT)[0])
    for name in book:
        assert np.allclose(book[name], votes["rules"][name])
        assert all(a[name]["votes"] == y[name]["votes"]
                   for a, y in zip(rec, votes["records"], strict=True))
    assert np.array_equal(book["fixed"][:2], book["live"][:2])
    assert np.array_equal(book["once"][:3], book["live"][:3])
    for dest in (g, b):
        data = json.loads(dest.FILE.read_bytes())
        table = p.read(p.TEST)[0] if dest is g else np.array(data["quarter_bills"])/4
        ids, errors, conf = r.estimate(table, dest.KEY, r.programs())
        assert {k: v.tolist() for k, v in ids.items()} == data["choices"]
        assert np.allclose(list(errors[k] for k in data["mse"]), list(data["mse"].values()))
        assert r.deployed(table, ids, dest is g) == data["fixed"]
        if dest is g:
            for k, row in data["score"].items():
                bits = np.unpackbits(np.frombuffer(bytes.fromhex(row["bits"]), np.uint8))
                assert g.metrics(bits.astype(bool).reshape(24*16, -1), conf.get(k)) == row


def test_cyclic_risk_frontier_and_missing_pair_projection():
    measured = l.rows(l.square(4, "cyclic"))
    p, direct = l.map_to_all(l.square(4, "cyclic"))
    z = (measured[:, :, None] == np.arange(4)).reshape(16, 12)
    assert np.linalg.norm(z[:, :4]-.25)**2 == pytest.approx(12)
    projection = z @ np.linalg.pinv(z)
    unseen = ((measured[None] == u.CROSS[:, None]).all(2)).sum(1) == 0
    signs = np.sign(p[unseen])
    residual = signs-signs @ projection
    assert np.allclose((residual**2).sum(1), 1.5)
    for t in (2/3, .75, .95, 1):
        w = t*p+(1-t)*direct
        # On measured cells use the direct reading as the corner.
        w[unseen] = p[unseen] - (1-t)*residual/2
        assert np.allclose(w @ z, p @ z)
        assert np.allclose(np.abs(w[unseen]).sum(1), 2+.75*t)
        assert np.allclose((w**2).sum(1), (5+3*(1-t)**2)/8)


def test_public_selection_outside_measured_rows():
    for dest in (g, b):
        choices = json.loads(dest.FILE.read_bytes())["choices"]
        _, tested = u.indices(np.random.default_rng(dest.KEY), len(choices["g0"]))
        unseen = {key: int(np.sum((tested != np.array(ids)[:, None]).all(1)))
                  for key, ids in choices.items()}
        assert all(unseen["g"+str(j)] == 0 for j in range(7))
        assert unseen["ridge"] == (185 if dest is g else 225)
