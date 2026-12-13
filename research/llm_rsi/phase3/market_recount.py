"""Retired 7401. Reconstruct the calibration work omitted by the trial and count equivalent covers."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

from . import crew, market, catalogue
from .domain import HERE, seed
from .market_swap import choices
from .market_trial import save


def rows(key, i, spec):
    return catalogue.supply(seed(seed(key, "school", i), "prob"), 18, 4, 11+i%4, *spec)[0]


def count(key, n, records, pairs=None):
    worlds = market.specs(seed(key, "worlds"), n)
    tables, ids, types = {}, defaultdict(set), defaultdict(set)
    for receipt in records.values():
        for i, y in choices(receipt).items():
            if i not in tables:
                tables[i] = rows(key, i, worlds[i])
            matrix = tables[i]
            assert len(y) == 18 and min(y) >= 0 and max(y) < len(matrix)
            selected = matrix[list(y)]
            assert selected.any(0).all()
            ids[i].add(tuple(sorted(y)))
            types[i].add(tuple(sorted(map(bytes, selected))))
    if pairs:
        for before, after in pairs:
            a, b = [choices(records[k]) for k in (before, after)]
            for i in a.keys() & b.keys():
                assert sorted(map(bytes, tables[i][list(a[i])])) == sorted(map(bytes, tables[i][list(b[i])]))
    return [len(tables), sum(len(w)>1 for w in ids.values()), sum(len(w)>1 for w in types.values())]


def cost(arg):
    key, spec = arg
    total = np.zeros(4, np.int64)
    for j in range(4):
        k = seed(key, "small", j)
        a, _ = catalogue.supply(k, 10, 4, 8, *spec)
        _, meta = crew.attempt(a, [seed(k, "attempt", 0)], 4, 10)
        total += meta[0]
    return total


def recount(pool, rules, hits):
    key = rules["seed"]
    def cal(key, n, end=False):
        worlds = market.specs(seed(key, "worlds"), n)
        cases = [(seed(key, "small", i) if end else seed(seed(key, "school", i), "cal"), s)
                 for i,s in enumerate(worlds)]
        return np.array(list(pool.map(cost, cases)))
    aggregate, aliases = {}, {}
    for h in rules["history"]:
        t = seed(key, "teach", h["g"])
        u = seed(key, "validate", h["g"])
        a, b = cal(t, 96).sum(0), cal(u, 64).sum(0)
        assert h["calibration"] == [a[0], b[0]]
        aggregate[h["g"]] = [a.tolist(), b.tolist()]
        aliases[h["g"]] = count(t, 96, h["practice"])
    u = seed(key, "rebuild")
    aggregate["rebuild"] = cal(u, 128).sum(0).tolist()
    pairs = [(rules["snapshots"][m+"/"+other][-1], rules["snapshots"][m+"/self"][-1])
             for m in ("full", "small") for other in ("static", "first")]
    aliases["rebuild"] = count(u, 128, rules["rebuilt"], pairs)
    a = cal(seed(key, "end"), 48, True)
    assert a[:, 0].tolist() == hits["small_wins"]
    aggregate["end"] = a.sum(0).tolist()
    return dict(calibration={str(k): v for k,v in aggregate.items()},
                variants={str(k): v for k,v in aliases.items()})


if __name__ == "__main__":
    crew.kernel()
    data = [json.loads((HERE/f"market-{name}-7401.json").read_bytes()) for name in ("rules","hits")]
    with ThreadPoolExecutor(6) as pool:
        record = recount(pool, *data)
    print(record)
    save(HERE/"market-work-7401.json", record)
