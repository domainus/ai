"""Cross every frozen schedule with every like-sized public panel."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np
import torch

from . import crew, procedure as p, procedure_editor as editor, procedure_trial as trial
from . import gradient_rule as rule, gradient_tape as gt, gradient_trial as gt20
from .domain import HERE, seed
from .market_trial import save
from .pilot import digest


def compare(matrix):
    a = np.asarray(matrix)
    b = len(a)
    if b < 2 or b % 2 or a.shape != (b, b):
        raise ValueError("expected an even square")
    own = float(a.trace()/b)
    other = float((a.sum()-a.trace())/(b*(b-1)))
    return dict(own=own, other=other, difference=own-other,
                swap=float(np.roll(a, b//2, axis=1).trace()/b),
                fixed=float(a.mean(0).max()), oracle=float(a.max(1).mean()))


@dataclass
class Replay:
    values: torch.Tensor

    def at(self, t, cues):
        # Preserve the full contiguous per-panel layout of the original controls.
        return self.values[:, t].contiguous()


def cross(tape, truth, actor, commitment):
    log = []
    h = p.teach(actor, tape, log)
    if rule.fingerprint(h.numpy()) != commitment:
        raise ArithmeticError("correction changed")
    theta = torch.stack([v[1] for v in log], dim=1)
    n = len(theta)
    picked = torch.empty_like(h)
    scores = torch.empty((n, n), dtype=p.DT)
    i = torch.arange(n)
    for shift in range(n):
        donors = (i+shift)%n
        rebuilt = p.teach(Replay(theta[donors]), tape)
        if shift == 0 and not torch.equal(rebuilt, h):
            raise ArithmeticError("own replay failed")
        scores[i, donors] = truth(rebuilt)
        if shift == n//2:
            picked = rebuilt
    table = scores.numpy()
    return picked.numpy(), dict(comparison=compare(table), matrix=table.tolist(),
                                theta=rule.fingerprint(theta.numpy()))


def matches(key, labels, programs, report):
    jobs, comparisons = [], []
    for group, (b, count) in enumerate(trial.GROUPS):
        keys = [seed(key, "new", b, i) for i in range(count)]
        tape = p.Tape.make(keys, b)
        truth = p.judge(keys, "informed")
        weights, group_scores = {}, {}
        for mode in editor.MODES:
            name = labels[mode+"/G6"]
            commit = report["check"][group][name]["weights"]
            weights[mode], group_scores[mode] = cross(tape, truth, programs[name], commit)
        comparisons.append(group_scores)
        for i, k in enumerate(keys):
            practice, u = gt.draw(seed(k, "practice"), truth.truth[i].numpy(),
                                  trial.SITES, 48, p.D, p.Q)
            pupils = {m:practice.direction(w[i]) for m, w in weights.items()}
            for j in range(trial.SITES):
                students = {m:v[j] for m, v in pupils.items()}
                jobs.append((seed(k, j, "trial"), u[j], students, gt20.RUNGS, {}))
    return jobs, comparisons


def main():
    key = editor.KEY
    dest = HERE/f"procedure-swap-{key}.json"
    if dest.exists():
        raise FileExistsError("spent")
    t = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    record, report = [json.loads((HERE/f"procedure-{r}-{key}.json").read_bytes())
                      for r in ("code", "tasks")]
    if report["lock"] != digest(record):
        raise ValueError("bad lock")
    labels, programs = trial.read(record)
    jobs, checks = matches(key, labels, programs, report)
    crew.kernel()
    with ThreadPoolExecutor(7) as pool:
        summary = gt20.solve(pool, jobs)
    result = {}
    for m in editor.MODES:
        own = report["summary"][labels[m+"/G6"]]
        delta = own["passes"]["1"]["mean"]-summary[m]["passes"]["1"]["mean"]
        alignment = float(np.mean([c[m]["comparison"]["difference"] for c in checks]))
        result[m] = dict(delta=delta, alignment=alignment, passed=delta >= .02 and alignment > 0)
        print(m, [c[m]["comparison"] for c in checks], result[m])
    save(dest, dict(scores=digest(report), summary=summary, cross=checks,
                    result=result, seconds=perf_counter()-t))


if __name__ == "__main__":
    main()
