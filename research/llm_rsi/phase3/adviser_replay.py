"""Post hoc one-step interventions on fixed public proposal slates."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import advisers as a, adviser_editor as ed
from .domain import HERE, seed
from .market_trial import save
from .pilot import digest


def replay(key, history):
    matches = []
    for g in range(2, 7):
        codes = {"start":a.START, "first":history["self"][0]["code"], "hand":a.RACE,
                 "self":history["self"][g-1]["grader"]}
        for arm in ed.ARMS:
            row = history[arm][g-1]
            k = seed(key, "revision", g)
            truth = np.array(row["truth"])
            winner, calls = ed.judge(row["grader"], truth, k)
            if calls.tolist() != row["edits"] or (not arm.startswith("strong")
                                                   and winner.tolist() != row["estimates"]):
                raise ArithmeticError("unmatched replay")
            choices = {name:int(ed.judge(program, truth, k)[0].argmax())
                       for name, program in codes.items()}
            if arm == "self" and choices["self"] != row["winner"]:
                raise ArithmeticError("different live choice")
            matches.append(dict(round=g, arm=arm, choices=choices,
                                gain={n:float(truth[j]-truth[0]) for n, j in choices.items()},
                                best=float(truth.max()-truth[0])))
    return matches


def main():
    path = HERE/f"adviser-rules-{ed.KEY}.json"
    rules = json.loads(path.read_text())
    rows = replay(ed.KEY, rules["history"])
    save(HERE/f"adviser-replay-{ed.KEY}.json",
         dict(key=ed.KEY, parent=digest(rules), rows=rows,
              code=sha256(Path(__file__).read_bytes()).hexdigest()))
    for part in ([r for r in rows if r["arm"] == "self"], rows):
        for name in part[0]["gain"]:
            gains = np.array([r["gain"][name] for r in part])
            print(len(part), name, gains.mean(), (gains<0).sum(), gains[:5])
        print("best", np.mean([r["best"] for r in part]))


if __name__ == "__main__":
    main()
