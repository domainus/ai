"""42F sensitivity to ordered-code ties and fixed query rules. Reuse unaffected arms."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np

from . import probe_transfer as pr, probe_fit as f, probe_rules as r, probe_trace as tr
from .domain import HERE, seed

OUT = HERE / "probe-sensitivity-9194.json"


def fixed(feat, school, exam, name):
    x = school.trace
    z = np.zeros(len(x.local))
    method = name
    if name == "suffix":
        z = x.path[:, 9]+x.path[:, 10]-x.path[:, 3]
        method = "full"
    budget = int((x.size > 1).sum())
    if name == "cheap":
        order = np.argsort(x.size, kind="stable")
        inverse = order.argsort()
        rng = np.random.default_rng(seed(school.replies.stats["key"], "rotate"))
        # A paired tree uses only case lengths. Keep the physical address for each reply.
        sorted_trace = tr.Traces(x.size[order], None, None)
        view = r.probe(sorted_trace, z, lambda i, k: school.ask(order[i], k), "paired", budget, rng)
        view.interval = view.interval[:, inverse]
        view.per_case = view.per_case[inverse]
    else:
        view = r.probe(x, z, school.ask, method, budget, None)
    school.audit(view)
    child = r.learn(feat, [(x, view)])
    check = exam.probe(feat, child.scores, all_cases=True)
    return child.solver, dict(paid=view.summary(), next=check.summary())


def run():
    old = json.loads(pr.OUT.read_bytes())
    feat, teachers, _ = f.build()
    actors, data = f.transfer(feat, teachers)
    changed = {k: v for k, v in actors.items() if not np.array_equal(v, old["actors"][k])}
    exam = f.Queue(*tr.prepare(f.CHECK, 9, 32, 1536))
    schools = [f.Queue(*tr.prepare(seed(f.RESET, i), 8, 32, 448)) for i in range(f.RESETS)]
    for name in ("last", "cheap", "suffix"):
        changed[name], data["rows"][name] = zip(*(fixed(feat, q, exam, name) for q in schools))
    prices = pr.prices(data["rows"])
    if "g0" not in changed:
        changed["g0"] = actors["g0"]
    pr.xor_search.functions()
    ladder = old["ladder"]
    hits = {}
    with ThreadPoolExecutor(9) as pool:
        for t, item in zip(pr.LADDER, ladder, strict=True):
            delta = pr.rs.evaluate(pool, pr.KEY, t, changed)["data"]
            item["data"].update(delta)
            hits[t] = delta
    report = pr.summarize(ladder, prices)
    print("Updated decisions and new arms")
    for k in ("g6", *changed):
        print(k, np.round(100*np.array(report["table"][k]["rates"]), 2), prices.get(k))
    print(report["flags"], report["swaps"])
    paths = (pr.OUT, HERE/"pooled.py", HERE/"probe_sensitivity.py")
    out = dict(hashes={q.name: sha256(q.read_bytes()).hexdigest() for q in paths},
               heads={k: np.array(v).tolist() for k, v in changed.items()}, hits=hits,
               transfer={k: data["rows"][k] for k in changed if k in data["rows"]}, report=report)
    with OUT.open("x") as file:
        print(json.dumps(out, separators=(",", ":"), allow_nan=False), file=file)


if __name__ == "__main__":
    run()
