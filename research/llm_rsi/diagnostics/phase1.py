"""Recount all Phase I paired sign families from tracked evidence, without an oracle."""

from hashlib import sha256
import json
from math import comb
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STUDIES = ("", "finite", "admission", "dependence", "exploration", "hazard",
           "rotation", "aliases", "cadence", "conflict", "ordering", "signed",
           "temporal", "parity", "conditional", "censored", "permutation")


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def signs(rows):
    """Each family has one step-down correction, including multi-candidate cycles."""
    risks = []
    for r in rows:
        w = sum(x > 0 for x in r["pairs"])
        p = sum(comb(16, j) for j in range(w, 17))/65536
        require(len(r["pairs"]) == 16 and r["wins"] == w and r["p"] == p, "sign count")
        risks.append((p, len(risks)))
    holm = 0
    for i, (p, index) in enumerate(sorted(risks)):
        holm = min(1, max(holm, p*(len(rows)-i)))
        r = rows[index]
        require(holm == r["holm"] and (holm <= .05) == r["pass"], "Holm mismatch")
    return sum(r["pass"] for r in rows)


def study(n, name):
    root = ROOT/name
    folder = root/"results" if n > 1 else root/"results/c1"
    receipt = json.loads((folder/"receipt.json").read_bytes())
    lock = json.loads((folder/"freeze.json").read_bytes())
    result = json.loads((folder/"summary.json").read_bytes())
    require(digest(folder/"training.json") == lock.get("training", lock.get("training_record"))
            and digest(folder/"freeze.json") == receipt["binding"]["freeze"]
            and digest(root/"access.jsonl") == receipt["access"]
            and digest(folder/"summary.json") == receipt["summary"]
            and receipt["evaluation"] == receipt["recheck"], f"evidence chain {n}")
    tests = result["contrasts"]
    passed = signs(tests)
    gates = result.get("gates", {"candidate": result})
    require(all(g["numeric_gates"] is False for g in gates.values()), f"positive gate {n}")
    return dict(cycle=n, tests=len(tests), passed=passed, batches=receipt["batches"],
                summary=receipt["summary"], receipt=digest(folder/"receipt.json"))


if __name__ == "__main__":
    print(json.dumps([study(i, name) for i, name in enumerate(STUDIES, 1)], indent=2))
