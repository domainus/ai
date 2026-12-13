"""Post-hoc G4 intervention. Freeze the proposed programs, change only slot selection."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np

from .domain import HERE
from .editing import ATTEMPTS, REPS, SIZES, compare, fitness, graphs, measure
from .editor import Builder, NEUTRAL, edit, priorities


def interventions(history, key):
    before, current = history[2:4]
    parent = tuple(before["s"])
    raw = current["trace"]["raw"]
    edits = [(tuple(x.split()), tuple(y.split())) for x, y in (z.split("|") for z in raw)]
    choices = dict(learned=before["v"], first=history[0]["v"],
                   uniform=NEUTRAL, hits=["+1A"]*3)
    for name, rule in choices.items():
        vals = priorities(rule, np.array(current["table"]))
        trials, masks = edit(key, 4, parent, edits, vals)
        if name == "learned" and masks != current["masks"]:
            raise ValueError("observed action failed to replay")
        yield name, [parent]+trials, masks


def analyze():
    raw = (HERE/"editing-5201.json").read_bytes()
    data = json.loads(raw)
    observed = data["results"]["adaptive"]
    hist = observed["history"]
    key = data["seed"]
    engine = Builder()
    arms = list(interventions(hist, key))
    # Reuse recorded counts for public programs already scored at the same budget.
    scout_scores = {}
    monitor_counts = {}
    for i, h in enumerate(hist):
        if i:
            parent = hist[i-1]["s"]
            for j, mask in enumerate(h["masks"]):
                proposed = h["trace"]["raw"][j].split("|")[0].split()
                rule = tuple(proposed[t] if t in mask else p for t, p in enumerate(parent))
                scout_scores[rule] = h["scout"][j+1]
        scout_scores[tuple(h["s"])] = h["scout"][h["winner"]]
        monitor_counts[tuple(h["s"])] = observed["metrics"][i+1]["hits"]
    missing = sorted({s for _, rules, _ in arms for s in rules}-scout_scores.keys())
    result = {}
    with ThreadPoolExecutor(6) as pool:
        scout = compare(engine, pool, missing, graphs(key, "scout"), REPS)
        scout_scores.update(zip(missing, map(list, fitness(scout)), strict=True))
        for name, rules, masks in arms:
            scores = [scout_scores[rule] for rule in rules]
            win = max(range(len(scores)), key=scores.__getitem__)
            result[name] = dict(masks=masks, scout=scores, winner=win, s=rules[win])
        fresh = sorted({r["s"] for r in result.values()}-monitor_counts.keys())
        if fresh:
            counts = (compare(engine, pool, fresh, graphs(key, "monitor"), ATTEMPTS) == 0).sum(2)
            monitor_counts.update(zip(fresh, counts.tolist(), strict=True))
    for row in result.values():
        row["hits"] = monitor_counts[row["s"]]
        row["passes"] = measure(row["hits"], SIZES)
    return dict(source_sha256=sha256(raw).hexdigest(), alternatives=result,
                extra_scout_attempts=72*len(missing), extra_monitor_attempts=1152*len(fresh))


if __name__ == "__main__":
    record = analyze()
    with (HERE/"decision.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    for name, row in record["alternatives"].items():
        print(name, row["winner"], row["scout"], sum(row["hits"]), row["s"])
