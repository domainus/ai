from hashlib import sha256
import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import experience as e, probe, veto
from research.llm_rsi.phase3.recount_experience import decode, recount


def test_probe_uses_only_paid_contrasts_and_public_reset_once():
    raw = (e.HERE/"experience-5501.json").read_bytes()
    recorded = json.loads((e.HERE/"probe-5501.json").read_bytes())
    assert recorded.pop("source") == sha256(raw).hexdigest()
    row = json.loads(raw)
    assert probe.replay(row) == recorded
    for name, history in recorded["histories"].items():
        tables = list(probe.practice(json.loads(raw)))
        for (_menus, credit), turn in zip(tables, history, strict=True):
            for c, pair in zip(credit, turn["pairs"], strict=True):
                assert len(set(pair)) == 2
                for j in set(range(7))-set(pair):
                    c[j] = -200
        _, changed = probe.learn(name, row["seed"], tables)
        assert changed == history


@pytest.mark.parametrize("key", [5501, 5502])
def test_reconstruct_feedback_and_intervention(key):
    raw = (e.HERE/f"experience-{key}.json").read_bytes()
    r = json.loads(raw)
    recount(r)
    v = json.loads((e.HERE/f"veto-{key}.json").read_bytes())
    assert v["source"] == sha256(raw).hexdigest()
    assert e.digest(v["branch"]) == v["lock"]
    assert e.measure(v["end"]["hits"], e.SIZES) == v["end"]["passes"]
    # Reconstruct a policy with two separate slots. Only the challenger retrains.
    main = r["main"]
    editor, archive, parents = (), [], list(map(tuple, main["base"]))
    for g, turn in enumerate(v["branch"], 1):
        other = e.induce(archive)
        assert e.digest(other) == e.digest(turn["contender"])
        targets, winners = [], []
        for i, row in enumerate(turn["trials"]):
            key_i = e.seed("experience", key, g, i)
            donors = decode(main["draws"][g-1][i])
            programs, flags = e.choices(parents[i], donors, key_i, editor, other)
            assert flags == row["contest"]
            j = max(range(7), key=lambda k: (row["scout"][k], -row["residual"][k]))
            assert programs[j] == tuple(turn["deployed"][i])
            winners.append(programs[j])
            targets.extend(zip(programs, row["credit"], strict=True))
        archive.append(targets)
        parents = winners
        if not editor and turn["election"]["accept"]:
            editor = other
        assert e.digest(editor) == e.digest(turn["editor"])
    end = v["end"]
    a, b = [r["paths"][name][-1] for name in ("adaptive", "first")]
    assert v["effects"] == {"promote": veto.contrast(a, end), "propose": veto.contrast(end, b)}
    assert sum(x["net"] for x in v["effects"].values()) == np.sum(a["hits"])-np.sum(b["hits"])
    assert sum(row["logical"]*row["starts"] for row in r["cost"]
               if row["role"] == "learn") == 6*9072
