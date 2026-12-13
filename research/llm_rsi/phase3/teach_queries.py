"""Train a binary test designer by letting it choose experiments about its successors."""
from functools import lru_cache
from time import perf_counter

from . import committee as c
from .domain import seed
from .inquiry_rule import BASE, Ideas, delta
from .pilot import digest

KEY = 7202
STEPS = 6
SCHOOLS = 12
ARMS = ("self", "static", "first", "donor", "flat")
REGIMES = ("full", "four")


def propose(key):
    model = Ideas()
    common = [model.propose(key, g) for g in range(1, STEPS+1)]
    held = [[model.propose(key, (i, j)) for j in range(2)] for i in range(SCHOOLS)]
    return dict(runtime=model.setup, training=common, new=held, width=model.window,
                length=len(model.grammar), rows=model.batch)


def patches(draw):
    return tuple(map(delta, draw["raw"]))


@lru_cache(maxsize=1024)
def lesson(base, draw, actor, key, weak):
    return c.teach(base, draw, actor, key, weak)


def history(key, draws, arm, weak, donor=None):
    current, best, log = BASE, 0, []
    for g, proposal in enumerate(draws):
        start = BASE if arm == "flat" else current
        if arm == "self":
            actor = current
        elif arm == "donor":
            actor = donor[g-1]["live"] if g else BASE
        elif arm == "first" and g:
            actor = log[0]["live"]
        else:
            actor = BASE
        winner, trial = lesson(start, patches(proposal), actor, seed(key, g), weak)
        improvement = trial["errors"][0]-min(trial["errors"])
        if arm != "flat" or improvement > best:
            current, best = winner, improvement
        log.append(dict(actor=actor, live=current, **trial))
    return log


def train(key, offers, regime):
    weak = regime == "four"
    donor = history(seed(key, "other"), offers["training"], "self", weak)
    jobs = seed(key, "home")
    records = {arm: history(jobs, offers["training"], arm, weak, donor) for arm in ARMS}
    assert all(row[0]["live"] == records["self"][0]["live"] for row in records.values())
    assert records["first"][:2] == records["self"][:2]
    return dict(source=donor, arms=records)


def roster(history):
    rows = {"g0": BASE}
    for arm, path in history["arms"].items():
        for g, record in enumerate(path, 1):
            rows[f"{arm}{g}"] = record["live"]
    return rows


def reset(job):
    """Two independent lessons. Both recipients start from BASE, with fresh proposals."""
    key, i, draws, regimes = job
    start = perf_counter()
    records = {}
    for mode in REGIMES:
        raw = []
        lookup = {}
        for name, actor in roster(regimes[mode]).items():
            teacher, a = lesson(BASE, patches(draws[0]), actor, seed(key, "reset", i, 0), mode == "four")
            _, b = lesson(BASE, patches(draws[1]), teacher, seed(key, "reset", i, 1), mode == "four")
            if (a, b) not in raw:
                raw.append((a, b))
            lookup[name] = raw.index((a, b))
        records[mode] = dict(keys=lookup, pairs=raw)
    return dict(i=i, records=records, sha256=digest(records), seconds=perf_counter()-start)


def recipients(school, mode, stage):
    a = school["records"][mode]
    return {k: tuple(a["pairs"][j][stage]["selected"]) for k, j in a["keys"].items()}


def paired_school(school, histories):
    index = {"median": BASE, "bisect": "bisect"}
    for mode in REGIMES:
        for stage, role in enumerate(("single", "double")):
            for k, solver in recipients(school, mode, stage).items():
                index[f"{mode}/{role}/{k}"] = solver
        for k, solver in roster(histories[mode]).items():
            if k in ("self6", "static6"):
                index[f"{mode}/direct/{k}"] = solver
    return index
