"""Render a self-contained comparison from retired, digest-checked summaries."""

import json
from pathlib import Path

from ..records import load, sha

HERE = Path(__file__).resolve().parent
STUDIES = (
    (5, "exploration", "local50", "Explore", "frozen_local50"),
    (6, "hazard", "pulse", "Pulse", "frozen"),
    (7, "rotation", "rotate", "Rotate", "frozen"),
    (8, "aliases", "keep", "Aliases", "frozen"),
    (9, "cadence", "weight", "Weight", "frozen"),
    (10, "conflict", "alternate", "Alternate", "frozen"),
    (11, "ordering", "prefix", "Prefix", "frozen"),
    (12, "signed", "signed", "Signed", "frozen"),
    (13, "temporal", "early", "Early", "frozen"),
    (14, "parity", "quota", "Quota", "frozen"),
    (15, "conditional", "down", "Down", "frozen"),
    (16, "censored", "spread", "Spread", "frozen"),
    (17, "permutation", "shield", "Shield", "frozen"),
)
METRICS = ("pass@1", "pass@4", "pass@16", "pass@64", "coverage")


def evidence(number, name, arm, label, frozen):
    root = HERE.parent/name/"results"
    receipt = load(root/"receipt.json")
    adjacent = load(HERE/f"c{number}.json")
    path = root/"summary.json"
    if receipt["recheck"] != receipt["evaluation"] or sha(path) != receipt["summary"] or (
        receipt["summary"] != adjacent["summary_sha256"]
    ):
        raise ValueError(f"Unmatched evidence for {name}")
    summary = load(path)
    steps = adjacent[arm]["steps"]
    source = summary["trajectories"]
    series = {}
    for legend, key in (("Candidate", arm), ("Full supervision", "full_sft"),
                        ("Frozen proposer", frozen), ("Frozen search", "search_fallback")):
        series[legend] = {m: [r[m] for r in source[key]] for m in METRICS}
    for g, step in enumerate(steps, 1):
        if step["g"] != g or step["total"] != round(1008*source[arm][g]["coverage"]):
            raise ValueError("Coverage totals disagree")
    peers = {
        11: [("H first", "priority"), ("Block", "block"), ("Shuffle", "shuffle")],
        12: [("Winner only", "winner"), ("Uniform proposer", "uniform"), ("Pass only", "positive")],
        13: [("Late", "late"), ("Steady", "steady"), ("Static", "static")],
        14: [("Unit", "signed"), ("Slate", "slate"), ("Shuffle", "shuffle")],
        15: [("Up", "up"), ("Symmetric", "symmetric"), ("Switch", "switch")],
        16: [("Static", "static"), ("Passes", "accept"), ("Complete", "complete"), ("Reveal", "reveal")],
        17: [("Matching SFT", "matching_sft"), ("Confirm", "confirm"), ("Joint", "joint"),
             ("Separate", "separate"), ("Static", "static"), ("Low", "low"), ("Teach first pass", "raw")],
    }
    for legend, key in peers.get(number, []):
        series[legend] = {m: [r[m] for r in source[key]] for m in METRICS}
    tests = [r for r in summary["contrasts"] if r["other"] == arm]
    if len(tests) != 5*len(steps):
        raise ValueError("Unexpected number of adjacent tests")
    return dict(n=number, name=label, steps=[step["strict_vs_previous"] for step in steps],
                series=series, count=sum(t["pass"] for t in tests), family=len(tests))


def render():
    rows = [evidence(*study) for study in STUDIES]
    return (HERE/"frontier.html.in").read_text().replace("/*EVIDENCE*/[]", json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    print(render())
