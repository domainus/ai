"""Trace the map from teacher to successor, decoder and actions. No task generation."""
from hashlib import sha256
import json

import numpy as np

from .domain import HERE
from .self_update import REGIMES, STEPS, judges, digest


def cosines(x, y):
    return np.sum(x*y, axis=-1).tolist()


def trace(path):
    raw = path.read_bytes()
    d = json.loads(raw)
    z = d["transfer"]
    if (digest(d["logs"]) != d["history"] or digest(d["courses"]) != d["frozen"]
            or digest(np.asarray(z["picks"]).T.tolist()) != z["lock"]):
        raise ValueError("broken trial binding")
    # Output JSON sorts object keys. The matrix is recorded in computation order.
    names = [f"{r}-{h}-{j}" for r in REGIMES for h in ("direct", "double")
             for j in judges(d["logs"], r)]+["simple", "extra"]
    actions = dict(zip(names, np.array(z["picks"]), strict=True))
    if set(names) != set(z["results"]) or np.any(actions["simple"] != actions["extra"]):
        raise ValueError("misaligned policies")
    answer = dict(source=sha256(raw).hexdigest(), order=names)
    for r in REGIMES:
        group = judges(d["logs"], r)
        live, fixed = f"self{STEPS}", "static"
        def fresh(key):
            ix = list(group).index(key)
            return np.array([b["resets"][r]["programs"][ix] for b in d["courses"]])
        record = dict(before=cosines(group[live], group[fixed]),
                      after=cosines(fresh(live), fresh(fixed)))
        for h in ("direct", "double"):
            x, y = [f"{r}-{h}-{j}" for j in (live, fixed)]
            def teacher(k):
                return np.array([b["solvers"][k] for b in d["courses"]])
            def count(k):
                return np.array(z["results"][k]["hits"])
            ix = np.flatnonzero(actions[x] != actions[y])
            if not np.all(np.any(count(x) != count(y), axis=1) <= (actions[x] != actions[y])):
                raise ValueError("equal solutions with unequal hit counts")
            record[h] = dict(after=cosines(teacher(x), teacher(y)), changed=ix.tolist(),
                             delta=(count(x)-count(y))[ix].sum(1).tolist())
        answer[r] = record
    return answer


if __name__ == "__main__":
    print(json.dumps(trace(HERE/"self-update-7001.json"), sort_keys=True))
