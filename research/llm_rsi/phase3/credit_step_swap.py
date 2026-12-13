"""Post hoc tests of 22B. No new model calls or training histories."""
from hashlib import sha256
import json
from pathlib import Path

import torch

from . import reflex as r, credit_step as cs, credit_step_trial as run
from .domain import seed, HERE
from .market_trial import save
from .pilot import digest
from .reflex_trial import radius_of


def scalar(path):
    return torch.tensor(path, dtype=r.DTYPE)


def length_only(code, key, log, mode):
    out = []
    for g in range(2, 7):
        old = scalar(log[g-2]["self"]["installed"])
        other = old
        for i, record in enumerate(log[g-1]["self"]["steps"], 1):
            w = scalar(record["params"])
            lesson = cs.episode(seed(key, "learn", g, i), 4, 16, 32)
            grad = cs.proposal(code, other, lesson, mode)
            if i == 1 and not torch.equal(grad, scalar(record["gradient"])):
                raise ArithmeticError("unmatched first gradient")
            other = other+radius_of(-grad, w-old)
            old = w
        task = cs.episode(seed(key, "fork", g), 12, 16, 32)
        kid = cs.teach(code, other, task, mode)
        out.append(float(cs.marks(kid, task.grade, "strong").mean()))
    return out


def split(code, key, teacher, mode, expected):
    task = cs.episode(seed(key, "transfer"), 32, 16, 32)
    child = cs.teach(code, teacher, task, mode)
    if digest(child.tolist()) != expected:
        raise ArithmeticError("unmatched child")
    offset = torch.zeros_like(child)
    offset[:, -1] = child[:, -1]
    programs = {"offset":offset, "body":child-offset, "blank":torch.zeros_like(child)}
    effects = {k:float(cs.marks(w, task.grade, "strong").mean()) for k,w in programs.items()}
    # Shift a complete output including its initialization, preserving start parity.
    effects["shifts"] = [float(cs.marks(torch.roll(child, j, 0), task.grade, "strong").mean())
                         for j in range(0, len(child), 2)]
    return effects


def main():
    torch.set_num_threads(1)
    history = json.loads((HERE/"credit-step-teachers-7802.json").read_text())
    grades = json.loads((HERE/"credit-step-transfer-7802.json").read_text())
    if digest(history) != grades["parent"]:
        raise ArithmeticError("history")
    results = {}
    for mode, peers in history["log"].items():
        results[mode] = {}
        for label, log in peers.items():
            key = int(label)
            row = grades["results"][mode]["records"][label]
            teacher = scalar(log[-1]["self"]["installed"])
            effects = split(history["code"], key, teacher, mode, row["transfer"]["self6"]["hash"])
            effects["length"] = length_only(history["code"], key, log, mode)
            results[mode][label] = effects
            print(mode, key, effects)
    save(HERE/"credit-step-swap-7802.json", dict(results=results, parent=digest(grades),
          code=sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
