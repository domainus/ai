"""Exercise the two resets and the paired controls at reduced public sizes."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import crew, market_school as ms, market_monitor as mm
from research.llm_rsi.phase3 import market_program as mp
from research.llm_rsi.phase3.market_trial import motion


def test_market_grammar_and_channels():
    code = mp.decode(dict(raw=["RVP|", "HML|", "JGX|"]))
    g = ms.market.Market(np.ones(17), np.arange(17), 1, 4)
    row = mp.signals(g, code)
    assert row.tolist() == [1.] + list(range(2, 17)) + [1., 6., 7.]
    with pytest.raises(ValueError):
        mp.decode(dict(raw=["RVR|"]))


def test_rebuild_clears_state_and_accounts_for_mixture(monkeypatch):
    crew.kernel()
    monkeypatch.setattr(ms, "GRADE", {"full":8, "small":2})
    monkeypatch.setattr(ms, "PRACTICE", 10)
    monkeypatch.setattr(ms, "REBUILD", 10)
    monkeypatch.setattr(mm, "MARKETS", 3)
    monkeypatch.setattr(mm, "RUNGS", (7, 9))
    monkeypatch.setattr(mm, "SLOTS", 9)
    t = dict(batches=[dict(raw=["HML|"]), dict(raw=["JGX|"])], fresh=dict(raw=["HVR|"]))
    with ThreadPoolExecutor(3) as pool:
        history, trained = ms.training(pool, 28, t)
        ids = {"/".join(k):list(map(mp.label, seq)) for k, seq in trained.items()}
        children, built = ms.replace(pool, 28, trained, t)
        assert all(isinstance(op, str) or op.code == ("HVR",) for op in children.values())
        data = mm.evaluate(pool, 28, trained, children)
        for mode in ms.GRADE:
            movement = motion(history, built, ids, mode)
            assert 0 <= movement["practice_vs_static"] <= 10
            assert history[0]["rules"][mode+"/first"]["candidate"] == history[1]["rules"][mode+"/first"]["actor"]
            for path in ("direct", "rebuild"):
                assert not mm.gate(data, path, mode)["steps"]
        tasks = mm.prepare(pool, 28)
        both = []
        for case in tasks:
            x, y = [case.play(r, 2, False)[:, 0] for r in ("co", "anti")]
            both.append(sum((x if ms.seed(case.s.key, "mix", j) % 2 == 0 else y)[j] for j in range(16)))
        assert data["scores"]["mixture-2-0"]["hits"] == both
        for r in data["scores"].values():
            assert r["cost"][0] == r["count"] == sum(r["hits"])
        json.dumps((history, built, data), allow_nan=False)
