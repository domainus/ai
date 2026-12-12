"""Check retired deployment random streams and rank bounds from the saved arrays alone."""

import argparse
from importlib import import_module
import json

import numpy as np

from ..metrics import discoveries
from ..prepare import require
from ..records import HERE, load, sha, validate
from ..temporal import envelope, retention, votes

STUDIES = ("dependence", "exploration", "hazard", "rotation", "aliases", "cadence", "conflict", "ordering", "signed")


def reconcile(name):
    root = HERE/name
    design = import_module(f"..{name}.design", __package__)
    path = root/"results"/"summary.json"
    receipt = load(root/"results"/"receipt.json")
    require(sha(path) == receipt["summary"] and receipt["evaluation"] == receipt["recheck"] and
            receipt["access"] == sha(root/"access.jsonl"), "completed retirement required")
    folder, = (root/"artifacts").glob("c*/scored")
    validate(folder, receipt["files"])
    freeze, training = [root/"results"/f"{doc}.json" for doc in ("freeze", "training")]
    require(sha(freeze) == receipt["binding"]["freeze"] and sha(training) == load(freeze)["training"],
            "broken training receipt")
    cp_hashes = load(training)["files"]
    retention_rows = 0
    tag = folder.parent.name
    panels = ambiguous = programs = perfect = 0
    deviation = 0.
    for s in design.SEEDS:
        run = folder/str(s)
        for row in load(run/"rows.json"):
            arm, g = row["arm"], row["g"]
            if arm.startswith("search_"):
                continue
            file = run/(f"{arm}_{g}.npz" if g else "initial.npz")
            with np.load(file, allow_pickle=False) as d:
                ambiguous += envelope.verify(d)
                programs += len(d["p"])
                if not g or arm == design.CANDIDATE:
                    cp_key = f"{s}/initial.npz" if not g else f"{s}/{arm}/model_{g}.npz"
                    cp = folder.parent/"training"/cp_key
                    require(sha(cp) == cp_hashes[cp_key], "frozen checkpoint mismatch")
                    with np.load(cp, allow_pickle=False) as model:
                        retention.verify_weights(d, model)
                    retention.verify(row, d)
                    retention_rows += 1
                if not g:
                    base, count = votes.initial(d, s, tag, design.INITIAL_COUNT)
                    panels += count
                    stress = row["stress"]["perfect"]
                elif arm.endswith("perfect"):
                    stress = row["stress"]
                    require(np.array_equal(d["scores"], d["valid"]), "perfect vote")
                else:
                    previous = row["training"].get("selected_valid", design.INITIAL_COUNT)
                    panels += votes.bind(d, base, previous)
                    continue
                for key, cell in stress.items():
                    expected = discoveries(d["p"], int(key)).mean()
                    a, q = cell["predicted_acceptance"], cell["predicted_accuracy"]
                    require(0 <= a <= 1 and 0 <= q <= 1 and cell["fp"] == cell["fn"] == 0,
                            "perfect pressure consistency")
                    deviation = max(deviation, abs(float(expected)-a), abs(float(expected)-q))
                    perfect += 1
    require(deviation < 1e-13, "perfect stress discrepancy")
    return dict(summary_sha256=receipt["summary"], panels=panels, votes=195*panels, bounds=programs,
                retention_rows=retention_rows,
                ambiguous_positions=ambiguous, perfect_tests=perfect, perfect_max_error=deviation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", choices=STUDIES, nargs="+")
    selected = parser.parse_args().names
    print(json.dumps({s: reconcile(s) for s in selected}, indent=2, sort_keys=True))
