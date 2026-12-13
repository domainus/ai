"""Public cross-fit diagnostic. All mismatched reset tables for the frozen G6 rules."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

from . import shortlist_trial as trial, shortlist_school as s, portfolio_test as pt
from .domain import HERE, seed
from .pilot import ATTEMPTS, digest


def settings(plan, builds, j):
    log = plan["history"][-1]["review"]
    rules = {v: log[v+".live"]["rule"] for v in s.VIEWS}
    rules["hand"] = s.BASELINE
    return {f"{view}.{offset}": s.system(builds[(j+offset) % len(builds)], rule)
            for view, rule in rules.items() for offset in range(1, len(builds))}


def study(data, output):
    plan, banks = data["plan"], data["reset"]
    records = []
    tic = perf_counter()
    with ProcessPoolExecutor(10) as workers:
        for i, bank in enumerate(banks):
            systems = settings(plan, banks, i)
            root = seed("shortlist", plan["key"], i)
            graphs = trial.t.panel(root, trial.WORLDS, True, workers)
            if digest(graphs) != data["query"][i]["graphs"]:
                raise ValueError("graph drift")
            records.append(s.play(bank, graphs, root, systems, workers, ATTEMPTS))
    receipt = dict(parent=digest(data), records=records, seconds=perf_counter()-tic)
    with output.open("x") as f:
        print(json.dumps(receipt, allow_nan=False, separators=(",", ":")), file=f)


def read(data, result):
    original, _ = trial.recount(data)
    assert result["parent"] == digest(data)
    tables = []
    for i, (row, source) in enumerate(zip(result["records"], data["query"], strict=True)):
        assert source["graphs"] == row["graphs"]
        systems = settings(data["plan"], data["reset"], i)
        levels = pt.recover(row, systems, len(trial.t.RUNGS)*trial.WORLDS)
        tables.append({name: x <= s.CAP for name, x in levels.items()})
    return original, tables


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--check", action="store_true")
    opt = ap.parse_args()
    raw = json.loads((HERE/"shortlist-6702.json").read_bytes())
    out = HERE/"peers-6702.json"
    if not opt.check:
        study(raw, out)
    own, other = read(raw, json.loads(out.read_bytes()))
    for arm in (*s.VIEWS, "hand"):
        for label, tabs, name in [("own", own, arm+".6" if arm != "hand" else arm)]+[
                ("peer "+str(i), other, f"{arm}.{i}") for i in range(1, len(other))]:
            print(arm, label, [int(x[name].sum()) for x in tabs],
                  [round(m["mean"]*100, 3) for m in pt.summary(tabs)[name].values()])
