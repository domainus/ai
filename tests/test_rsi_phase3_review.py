from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import agreement as a, crossed as c, handover as h, peer as p, reviewer as r
from research.llm_rsi.phase3.editor import START, compile_builder


def test_reuse_cliff_and_variance_by_expansion():
    for cuts in combinations_with_replacement(range(7), 3):
        mass = [Q(y-x, 6) for x, y in zip((0, *cuts), (*cuts, 6))]
        law = dict(zip(product([1, -1], repeat=2), mass))
        u, w, z, v = mass
        hit, delta, disagreed = u+w, z-w, w+z
        one = both = reused = same = fresh = Q(0)
        for (s, t), (h, j) in product(law, repeat=2):
            chance = law[s, t]*law[h, j]
            x, y = Q(h*(t-s), 2), Q(s*(j-h), 2)
            reused += chance*s*(t-s)/2
            fresh += chance*x
            one += chance*x*x
            both += chance*((x+y)/2)**2
            same += chance*(x+y)*(s != t)*(h != j)
        assert reused == -disagreed
        assert fresh == (2*hit-1)*delta
        assert one-both == disagreed*(1-disagreed)/2
        assert same == -2*delta**2
        if hit > Q(1, 2) and delta > 0:
            rho = fresh/(fresh-reused)
            assert (1-rho)*fresh+rho*reused == 0
            assert rho <= (2*hit-1)/(2*hit)
            assert (rho == (2*hit-1)/(2*hit)) == (w == 0)
        if u == hit*(u+z):
            assert disagreed == 2*hit*(1-hit)-(2*hit-1)*delta


def test_anonymous_panel_likelihood_with_boundary_masses():
    # Zero masses exercise infinite log odds and unreachable observations.
    cases = 0
    for k in range(2, 6):
        for cuts in combinations_with_replacement(range(5), 4):
            masses = [Q(y-x, 4) for x, y in zip((0, *cuts), (*cuts, 4))]
            if k > 2 or not masses[-1]:
                cases += a.check(k, masses)
    assert cases == 67900
    law = [Q(x, 50) for x in (21, 1, 2, 6, 20)]
    assert a.check(3, law) == 81
    assert [x-y for x, y in a.buckets(3, law)] == [Q(82, 1250), Q(-32, 1250)]
    with pytest.raises(ValueError):
        a.conditional(2, law)


def test_instruments_match_unobserved_construction():
    engine, trace = c.e.Builder(), c.ins.Recorder()
    data = json.loads((c.e.HERE/"relearn-5901.json").read_bytes())["data"]["practice"]
    menus = [START, *c.decode(data["traces"][0])]
    for program in menus:
        code = compile_builder(program)
        for g in c.e.panel(1234, "parity", 1):
            vals, witness = trace.probe(g, code, 87)
            assert (vals[1], witness) == engine.solve(g, code, 87, 1)
            initial, minimum, area, live, t, moves, distinct, fast, up = vals
            assert minimum <= initial and minimum*g.n <= area <= live
            assert t < g.n and distinct <= moves <= g.n and max(fast, up) <= moves


def test_same_panel_limit_and_ranks():
    summaries = []
    origin = json.loads((c.e.HERE/"relearn-5901.json").read_bytes())["data"]["practice"]
    for role in ("lens", "lens-peer"):
        data = json.loads((c.e.HERE/f"{role}.json").read_bytes())
        assert data["origin"] == c.e.digest(origin)
        x = np.array(data["moments"])
        assert data["starts"] == x.size//9 and data["hits"] == (x[..., 1] == 0).sum()
        summaries.append(r.signals(x))

    tests = r.Bank(30, *summaries)
    for teacher in [r.INITIAL, r.MIXTURE, ("-GU",)*6]:
        offers = [teacher, r.MIXTURE, r.INITIAL, ("-NU",)*6, ("+GB",)*6, ("+OA",)*6]
        same = tests.nominate(teacher, offers, 36, same=True)
        assert same[0] == same.max()
        assert (r.value(teacher, tests.student).sum(1) == 0).all()
    x = np.random.default_rng(5).integers(-5, 12, (50, 36))
    np.testing.assert_array_equal(r.ranks(x), np.sign(x[:, :, None]-x[:, None]).sum(-1))
    assert r.ranks(0*x).max() == 0


def test_public_cross_review():
    d = json.loads((c.e.HERE/"crossed-6001.json").read_bytes())
    summary = c.recount(d)
    assert summary["direct_starts"] == 24*12*16
    assert summary["next_starts"] == 12*24*12*16
    for regime in p.JURIES:
        history = d["history"][regime]
        assert history["self"][0] == history["static"][0] == history["first"][0]
        for row in history["same"]:
            assert row["rank"][0] == max(row["rank"])
        choices = d["choices"]["direct"]
        assert choices[f"{regime}/same/6"] == choices[f"{regime}/self/0"]
        for g in range(1, 7):
            # No influence from a later menu even if every later label is destroyed.
            prefix = d["practice"][:g*6]
            sub = p.bank(6001, prefix)
            row = history["self"][g-1]
            proposals = r.challengers((6001, g), r.decode(d["drafts"][g-1]), row["teacher"])
            assert row["rank"] == sub.nominate(row["teacher"], [row["teacher"]]+proposals, g*6).tolist()
    assert all(v["count"] == 432 for v in a.analyze(d).values())
    paths = h.analyze(d)
    later = h.opportunity(d)
    same = h.compare_same(d)
    for key, row in paths.items():
        assert same[key] == dict(changed=0, code=(key == "strong"), hits=summary["hits"][key+"/self/0"])
        for arm, switches in row["switches"].items():
            assert switches[0] == summary["direct"][key+"/"+arm+"/6"]["hits"]
            assert switches[-1] == summary["direct"][key+"/self/6"]["hits"]
        assert row["overlap"] == ["6/7", "0", "57/520", "11/46", "0", "0"]
        assert [sum(t[field] for t in later[key][1:]) for field in
                ("direct", "both", "improved", "live_both")] == [14, 13, 0, 4]
