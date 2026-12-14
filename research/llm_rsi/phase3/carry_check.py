"""Read the public receipts without retraining. Rebuild probe bits and paired summaries."""

import json
from math import comb

import numpy as np

from . import carry_trial as q
from .scope_validate import unpack

t = q.t


def verify_row(record, extra):
    draws = 64 if extra else 16
    ks = (4,16,64) if extra else (1,4,16)
    assert len(record["rows"]) == len(q.RUNGS)
    for row in record["rows"]:
        bits, accept = (unpack(row, x).reshape(q.VENDORS, draws) for x in ("ok","accept"))
        hits = []
        for k in ks:
            miss = [comb(int(count), k)/comb(draws, k) for count in (1-bits).sum(-1)]
            hits.append(1 - np.mean(miss))
        wanted = [*hits, unpack(row,"greedy").reshape(q.VENDORS).mean(),
                  accept.mean()-bits.mean(), (accept*(1-bits)).mean()]
        np.testing.assert_allclose(wanted, [*row["hit"], row["map"], row["gap"], row["false"]],
                                   atol=1e-12, rtol=0)
    assert record == q.summarize(record["rows"])


def verify(data, mode):
    assert data["mode"] == mode and data["code"] == q.code()
    eps = t.MODES[mode]
    assert data["train"]["bits"] == t.practice(t.FIT, range(4), 6, eps)[1]
    assert data["books"] == [t.practice((t.RESET, j), [5,6], 2, eps)[1] for j in range(4)]
    train = data["train"]["trace"]
    assert set(train) == set(t.ARMS) and all(len(v["states"]) == t.STEPS for v in train.values())
    assert train["early"]["states"][:5] == train["live"]["states"][:5]
    moves = train["live"]["moves"]
    assert len(moves) == 12 and all(m["distance"] <= m["maximum"]+1e-10 for m in moves)
    assert set(data["direct"]) == set(data["heads"]) | {"extra"}
    assert set(data["reset"]) == set(data["reset_heads"])
    assert all(len(v) == 4 for v in data["reset_heads"].values())
    for role in ("direct","reset"):
        for key, row in data[role].items():
            verify_row(row, key=="extra")
    a,b = data["direct"], data["reset"]
    for x, z in zip(a["g0"]["rows"], a["extra"]["rows"], strict=True):
        for key in ("ok","accept"):
            paired = unpack(z,key).reshape(q.VENDORS,64)[:,:16]
            assert np.array_equal(unpack(x,key).reshape(paired.shape),paired)
    assert q.screen(a, b) == data["screen"]
    m = moves[-1]
    return dict(turn=.18 <= m["distance"] <= .40, spread=6.0 <= m["width"] <= 9.5,
                proxy=abs(a["g6"]["hit"][0]-a["log"]["hit"][0]) < .035,
                head=a["g6"]["hit"][0]-a["g0"]["hit"][0] > .30,
                transfer=b["g6"]["hit"][0]-b["g0"]["hit"][0] < .05)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for mode in t.MODES:
        record = json.loads((q.HERE/f"carry-{mode}-{t.FIT}.json").read_bytes())
        print(mode, verify(record, mode))
