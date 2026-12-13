"""Replay the public choices and scores of 10B from fixed-length receipts."""
import json

import numpy as np

from . import probe_school as s, probe_trial as trial
from .domain import HERE
from .pilot import ATTEMPTS, digest, measure


def audit(row, cap, size):
    costs, (closed, _, _, joined, branched) = row["costs"], row["counters"]
    assert len(costs) == size and min(costs) >= 0 and max(costs) <= cap+1
    assert sum(min(cap, v) for v in costs) == closed+joined+branched


def school(rows, traces, arms):
    assert len(rows) == len(traces) == s.STEPS
    current = s.pupils(arms)
    for i, (row, trace) in enumerate(zip(rows, traces, strict=True)):
        panel = s.contest(current, s.words(trace), i)
        assert digest(panel) == digest(row["tables"])
        table = {}
        for v in row["receipts"]:
            audit(v, s.ROUNDS, len(s.PRACTICE))
            table[tuple(v["recipe"])] = v["costs"]
        assert len(table) == len(row["receipts"])
        assert set(table) == {p for batch in panel.values() for p in batch}
        current, log = s.select(current, panel, table)
        assert digest(log) == digest(row["choices"])


def examine(panel, systems):
    hits = {}
    assert set(systems) == set(panel["results"])
    assert set(panel["receipts"]) == {digest(sys) for sys in systems.values()}
    for name, sys in systems.items():
        out = panel["results"][name]
        assert digest(sys) == out["data"]
        v = panel["receipts"][out["data"]]
        costs = list(bytes.fromhex(v["costs"]))
        audit(dict(v, costs=costs), sys[2], trial.charges()["transfers"])
        ok = np.asarray(costs).reshape(-1, ATTEMPTS) <= sys[2]
        assert ok.sum() == out["hits"]
        assert measure(ok.sum(axis=1), trial.t.RUNGS) == out["passes"]
        hits[name] = ok
    return hits


def replay(key):
    data = json.loads((HERE/f"probe-{key}.json").read_bytes())
    rows = data["practice"]["rows"]
    assert key == data["seed"] and data["charges"] == trial.charges()
    school(rows, data["traces"], s.ARMS)
    assert digest(trial.deploy(rows)) == digest(data["systems"])
    assert data["lock"] == digest([data["sources"], data["menu"], data["traces"],
                                   data["practice"], data["systems"], key])
    hits = examine(data["monitor"], data["systems"])
    assert trial.gate(data["monitor"]["results"], rows) == data["gate"]
    return data, hits


def compare(x, y):
    d = x.sum(axis=1)-y.sum(axis=1)
    return dict(won=int((x & ~y).sum()), lost=int((y & ~x).sum()),
                up=int((d > 0).sum()), down=int((d < 0).sum()),
                lost_graphs=int(((x.sum(axis=1) == 0) & (y.sum(axis=1) > 0)).sum()))


if __name__ == "__main__":
    record, results = replay(6602)
    for arm in s.VIEWS:
        last = results[arm+".6"]
        print(arm, last.sum(axis=1).reshape(-1, len(trial.t.RUNGS)).sum(axis=0))
        for other in ("G0", "Pool", "Hand", arm+".bank", arm+".blind", arm+".rotated"):
            print(other, compare(last, results[other]))
