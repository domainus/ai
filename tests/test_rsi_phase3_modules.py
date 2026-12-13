import json
from hashlib import sha256

import numpy as np

from research.llm_rsi.phase3 import modules as m
from research.llm_rsi.phase3.domain import HERE


def test_paired_upper_including_one_inactive_slot():
    # Three menus, two hosts, first edit acts only on host 0 and second on host 1.
    a = np.array([[[4, 7, 4], [5, 5, 6]], [[1, 0, 1], [0, 0, 8]], [[4, 4, 4], [0, 0, 0]]])
    separate, common = m.upper(a)
    assert separate.tolist() == [13, 9, 4]
    assert common.tolist() == [12, 9, 4]


def test_public_paired_opportunity():
    practice = (HERE/"lessons-5601.json").read_bytes()
    for name in ("module", "patch"):
        r = json.loads((HERE/f"{name}-room.json").read_bytes())
        assert r["source"] == sha256(practice).hexdigest()
        hits = np.array(r["hits"])
        separate, common = m.upper(hits)
        assert r["common"] == common.sum() <= separate.sum() == r["best"]
        if name == "patch":
            assert (hits[..., 0, 7:] == hits[..., 0, :1]).all()
            assert (hits[..., 1, 1:7] == hits[..., 1, :1]).all()
            assert np.array_equal(separate-common, (hits.max(-1)-hits[..., 0]).min(-1))
            for b in json.loads(practice)["practice"][:3]:
                for trace in b["donors"]:
                    menu = m.patches(m.l.decode(trace))
                    assert len(menu) == 13
                    for j, pair in enumerate(map(m.plug, menu[1:])):
                        assert pair[int(j < 6)] == m.plug(menu[0])[int(j < 6)]
