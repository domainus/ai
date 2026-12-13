"""20B. Send only learned code to newly drawn panels, then train fresh solvers."""
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np
import torch

from . import crew, gradient_rule as rule, gradient_tape as gt, gradient_trial as gt20
from . import procedure as p, procedure_editor as editor
from .domain import HERE, seed
from .market_trial import save
from .offspring import start
from .pilot import digest

GROUPS = ((46, 48), (50, 48))
SITES = 2
MANUAL = ((2., .25, .72), (2.5, 1., .48), (3., 2., .36),
          (3., 3., .33), (3., 3., .33), (3.5, 6., .33))


def schedule(tape, hand):
    """Prior fixed controls. Hand uses angular ridge and a message correction."""
    z = tape.flags.numpy()
    n = p.N
    kernels = tape.edges[2 if hand else 0].numpy().reshape(len(z), -1, n, n)
    weights = np.ones_like(z, dtype=float)
    for params in MANUAL:
        q = (kernels@weights.reshape(len(z), -1, n, 1)).reshape(z.shape)
        idx = z+p.P*np.arange(len(z))[:, None]
        totals = np.bincount(idx.ravel(), weights=q.ravel(), minlength=p.P*len(z))
        scores = gt.transform(totals.reshape(len(z), p.P))
        h = rule.project(scores, p.VOTES, *params) if hand else rule.project(scores, p.VOTES)
        weights = np.take_along_axis(h, z, axis=1)-(.15 if hand else 0.)*q
    return h


def reference(keys, tape, programs):
    truth = p.judge(keys, "informed").truth.numpy()
    weights = {k:p.teach(prog, tape).numpy() for k, prog in programs.items()}
    weights.update(original=schedule(tape, False), hand=schedule(tape, True), decoded=truth)
    return truth, weights


def reset(keys, tape, programs, base):
    truth, weights = reference(keys, tape, programs)
    measured = p.judge(keys, "blind")
    records = {}
    for a, h in weights.items():
        records[a] = dict(orientation=np.mean(h*truth, 1).tolist(),
                          estimate=measured(p.tensor(h)).tolist(),
                          weights=rule.fingerprint(h))
    jobs = []
    for i, k in enumerate(keys):
        practice, u = gt.draw(seed(k, "practice"), truth[i], SITES, 48, p.D, p.Q)
        students = {a:practice.direction(v[i]) for a, v in weights.items()}
        students["extra"] = students[base]
        for j in range(SITES):
            jobs.append((seed(k, j, "trial"), u[j], {a:v[j] for a, v in students.items()},
                         gt20.RUNGS, {"extra":4}))
    return records, jobs


def screen(summary, labels, mode):
    def see(tag, k, stat="mean"):
        return summary[labels[tag]]["passes"][str(k)][stat]

    stem = mode+"/"
    path = [stem+f"G{i}" for i in range(7)]
    refs = [stem+a for a in ("flat", "open", "schedule", "adam", "mean")]
    refs += ["start", "extra", "hand", "original"]
    verdict = {}
    for k in (1, 4):
        rates = [see(a, k) for a in path]
        verdict[f"growth{k}"] = sum(a < b for a, b in zip(rates, rates[1:])) >= 3
        verdict[f"margin{k}"] = rates[-1] - max(see(a, k) for a in refs) >= .02
    verdict["depth"] = see(path[-1], 1, "d") > max(see(a, 1, "d") for a in refs)
    verdict["retain"] = see(path[-1], 16) >= see("start", 16)
    verdict["edits"] = len(set(labels[a] for a in path)) >= 4
    return verdict


def read(record):
    labels = record["labels"]
    programs = {k:p.Program.restore(record["programs"][k]) for k in sorted(set(labels.values()))}
    if any(v.key() != k for k, v in programs.items()):
        raise ValueError("wrong program")
    return labels, programs


def monitor(key, record, pool):
    labels, programs = read(record)
    jobs, check = [], []
    for b, count in GROUPS:
        keys = [seed(key, "new", b, i) for i in range(count)]
        evidence = p.Tape.make(keys, b)
        rows, school = reset(keys, evidence, programs, labels["start"])
        check.append(rows)
        jobs.extend(school)
    summary = gt20.solve(pool, jobs)
    for a in check[0]:
        c = np.concatenate([v[a]["orientation"] for v in check])
        q = np.concatenate([v[a]["estimate"] for v in check])
        summary[a].update(alignment=float(c.mean()), bias=float(np.mean(q-c**2)))
    labels = dict(labels, hand="hand", original="original", decoded="decoded", extra="extra")
    verdict = {m:screen(summary, labels, m) for m in editor.MODES}
    return dict(check=check, summary=summary, screen=verdict, labels=labels)


def main():
    key = editor.KEY
    lock, output = (HERE/f"procedure-{r}-{key}.json" for r in ("code", "tasks"))
    if lock.exists() or output.exists():
        raise FileExistsError("spent")
    clock = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    crew.kernel()
    sources = start(["PROCEDURE.md", "REWEIGHT.md"])
    writer = editor.Writer()
    record = editor.discover(writer, key)
    record.update(provenance=sources, setup=writer.setup, torch=torch.__version__,
                  seconds=perf_counter()-clock)
    save(lock, record)
    print("code only", digest(record), len(set(record["labels"].values())), record["seconds"])
    del writer, record
    with ThreadPoolExecutor(7) as pool:
        record = json.loads(lock.read_bytes())
        results = monitor(key, record, pool)
    results.update(lock=digest(record), seconds=perf_counter()-clock)
    save(output, results)
    for label, a in results["labels"].items():
        row = results["summary"][a]
        print(label, round(row.get("alignment", 0), 3), row["work"][0],
              [round(row["passes"][str(k)]["mean"], 4) for k in (1, 4, 16)],
              row["passes"]["1"]["d"])
    print(results["screen"], round(results["seconds"], 2))


if __name__ == "__main__":
    main()
