"""Change only the last comparison on retired 16B cases, then replay the same dispatches."""
from concurrent.futures import ProcessPoolExecutor
import json
from random import Random

import numpy as np

from . import inquiry_rule as q, query_trial as trial, schedule as s
from .domain import HERE, seed
from .pilot import ATTEMPTS, digest
from .singleton import isolate

CHECK = ("median", "full/double/self6", "four/double/self6")


def change(job):
    key, row, mp = job
    label = seed(key, "platform", row["i"], row["j"])
    profile = tuple(Random(seed(label, "runtime")).sample(s.RUNTIME, s.TYPES))
    kernel = trial.engine()
    changes = []
    for name in CHECK:
        index = mp["ids"][name]
        program = tuple(mp["programs"][index])
        trace = q.ask_policy(kernel, s.TYPES, trial.BUDGET, program, lambda i, t: profile[i] <= t)
        old_size, old_index, old_hash = row["trials"][index]
        assert digest(trace) == old_hash
        masks = ((1 << s.TYPES)-1,)*s.TYPES
        for i, t, yes in trace[:-1]:
            masks = q.update(masks, i, t, yes)
        h = kernel.counts(masks)
        audit = trace[-1][:2]
        i, t = isolate(h, audit)
        if (i, t) == audit:
            continue
        assert old_size > 1
        answer = profile[i] <= t
        counts = kernel.counts(q.update(masks, i, t, answer))
        new_size, decode = s.matching(s.TYPES, trace[:-1]+[(i, t, answer)])
        assert new_size == counts[0].sum() and new_size <= 128
        upper = tuple(int(np.flatnonzero(r)[-1])+1 for r in counts)
        options = sorted(map(decode, range(new_size)))
        rng = Random(seed("decode", label))
        samples = [[rng.choice(options) for _ in range(ATTEMPTS)] for _ in s.RUNGS]
        graphs = [s.graph(seed(label, "graph", b), b) for b in s.RUNGS]
        work = [(g, list(map(s.Ready, g))) for g in graphs]
        new = trial.evaluate(work, profile, upper, samples, label)
        old = row["outcomes"][old_index]
        assert all(v[0] == 0 for b, v in zip(s.RUNGS, old) if b >= 5)
        changes.append(dict(arm=name, source=[row["i"], row["j"]], count=int(h[0].sum()),
                            old_test=audit, new_test=[i, t], sizes=[old_size, new_size],
                            old=old, new=new))
    return changes


if __name__ == "__main__":
    d = json.loads((HERE/"query-trial-7202.json").read_bytes())
    assert d["freeze"] == digest([d[k] for k in ("offers", "histories", "schools")])
    a = d["data"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        groups = pool.map(change, [(d["seed"], row, a["mapping"][row["i"]]) for row in a["rows"]])
        print(json.dumps([r for g in groups for r in g], separators=(",", ":")))
