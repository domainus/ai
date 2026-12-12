"""Descriptive adjacent-generation changes on retired evidence. Does not open an exam."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..metrics import discoveries
from ..records import load, sha


def collect(folder, seeds, arm, generations, files):
    rows = []
    for s in seeds:
        run = folder/str(s)
        series = []
        for g in range(generations+1):
            path = run/(f"{arm}_{g}.npz" if g else "initial.npz")
            if sha(path) != files.get(str(path.relative_to(folder))):
                raise ValueError("raw evidence digest mismatch")
            with np.load(path, allow_pickle=False) as data:
                series.append([data["coverage"] > 0, discoveries(data["upper"]) < .5-1e-6,
                               data["exact@64"] >= .5+1e-6, data["certified"].astype(bool)])
        rows.append(series)
    return np.array(rows, dtype=bool).transpose(2, 1, 0, 3)


def changes(data):
    covered, eligible, crossed, certified = data
    if not np.array_equal(eligible[0] & crossed, certified):
        raise ValueError("baseline discovery flags disagree")
    result = []
    for g, (old, new) in enumerate(zip(covered[:-1], covered[1:], strict=True), 1):
        adjacent = eligible[g-1] & crossed[g]
        initial = eligible[0] & crossed[g]
        result.append({"g": g, "total": int(new.sum()), "added": int((new & ~old).sum()),
                       "lost": int((old & ~new).sum()), "strict_vs_previous": int(adjacent.sum()),
                       "strict_seeds": int(adjacent.any(-1).sum()), "strict_vs_initial": int(initial.sum()),
                       "preserved_to_end": int((adjacent & covered[g:].all(0)).sum())})
    return {"steps": result, "initial": int(covered[0].sum()), "ever": int(covered.any(0).sum()),
            "adjacent_union": int((eligible[:-1] & crossed[1:]).any(0).sum()),
            "eligible": int(eligible[0].sum()), "initial_lost": int((covered[0] & ~covered[-1]).sum())}


def study(name, arm, control):
    if not all(k.isidentifier() for k in (name, arm, control)) or arm == control:
        raise ValueError("supply a study and two distinct registered arms")
    root = Path(__file__).resolve().parent.parent/name
    training, receipt = (load(root/"results"/(k+".json")) for k in ("training", "receipt"))
    if sha(root/"results/summary.json") != receipt["summary"] or receipt["recheck"] != receipt["evaluation"]:
        raise ValueError("requires a complete retired exam")
    folder, = (root/"artifacts").glob("c*/scored")
    seeds, k = training["config"]["seeds"], training["config"]["generations"]
    data = {a: collect(folder, seeds, a, k, receipt["files"]) for a in (arm, control)}
    left, right = data[arm][3, -1], data[control][3, -1]
    return {"summary_sha256": receipt["summary"], **{a: changes(x) for a, x in data.items()},
            "strict_overlap": {"both": int((left & right).sum()), "candidate_only": int((left & ~right).sum()),
                               "control_only": int((right & ~left).sum())}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("study")
    cli.add_argument("candidate")
    cli.add_argument("control")
    args = cli.parse_args()
    print(json.dumps(study(args.study, args.candidate, args.control), sort_keys=True, indent=2))
