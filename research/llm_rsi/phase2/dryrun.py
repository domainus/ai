"""End-to-end public rehearsal, with development-only inputs and sampling stream."""

import argparse

import numpy as np

from . import examiner, journal, opening, protocol as p, public, scored
from .custody import (HERE, STORE, TRIAL, archive, deployment, fit_record, read, require,
                      weight_ranks, worker_sources)
from .deploy import panels
from .runtime import rng, save, sha, write

DRY = STORE/"development"
STREAM = 2902
TRAINED = p.RUNS[0]
LABELS = tuple(k for k, _ in panels())
SCHEDULE = tuple(f"{op}/{STREAM}/{k}" for op in ("execute", "reference") for k in LABELS)


def rehearsal_code():
    return {f.name: sha(f) for f in sorted(HERE.glob("*.py"))}


def fixtures():
    gen = rng("public-dry-run", STREAM)
    cells = []
    for n in p.CELLS:
        x = examiner.problems(gen, (n,), 512, 1)
        cells.append(x[public.development(x)][:p.PER_CELL])
    x = np.concatenate(cells)
    require(len(x) == p.PER_CELL*len(p.CELLS) and len(np.unique(public.key(x))) == len(x)
            and np.all((x[:, 1:] > 10).sum(1) == 1), "development fixtures")
    return x


def create(root=DRY):
    tasks = fixtures()
    root.mkdir(mode=0o700)
    save(root/"prompts.npz", tasks=tasks)
    write(root/"difficulty.json", examiner.describe(tasks))
    print("public prompts", sha(root/"prompts.npz"))


def validate(root=DRY):
    with np.load(root/"prompts.npz", allow_pickle=False) as table:
        require(table.files == ["tasks"] and table["tasks"].dtype == np.int16
                and np.array_equal(table["tasks"], fixtures()), "only public prompts")
        tasks = table["tasks"]
    seed = fit_record(STORE, TRAINED, read(TRIAL/"producer.json"))
    dry = dict(seeds={str(STREAM): seed}, worker=worker_sources())
    binding = sha(root/"prompts.npz")
    digest = deployment(root, STREAM, dry, binding)
    for tag in ("primary", "repeat"):
        tail = (root/f"blind-logs/{STREAM}.{tag}").read_text().splitlines()[-1].split()
        require(tail[:3] == ["inference", str(STREAM), digest], "public GPU rerun")
    return tasks, seed, binding, digest


def grade(stage, root=DRY):
    require(stage in ("execute", "reference"), "development stage")
    tasks, _, binding, _ = validate(root)
    start = len(LABELS) if stage == "reference" else 0
    index = read(root/f"blind/{STREAM}/manifest.json")
    with journal.enter(root/"journal.jsonl", binding, SCHEDULE, start, start+len(LABELS)) as book:
        # Public schedule is a subset with separate identifiers and no trial reservations.
        for label in LABELS:
            opening.execute_batch(book, root, stage, tasks, STREAM, label, index[label+".npz"])
    print(stage, book.head)


def receipts(root, binding):
    events, head = journal.parse((root/"journal.jsonl").read_bytes(), binding)
    require(len(events) == 2*len(SCHEDULE) and
            tuple(r["operation"] for r in events[::2]) == SCHEDULE, "incomplete rehearsal")
    grades = {}
    for i, k in enumerate(LABELS):
        a, b = 2*i, 2*(i+len(LABELS))
        require(all(events[a+j]["details"] == events[b+j]["details"] for j in (0, 1)),
                "different public interpreter inputs or outputs")
        grades[k] = dict(array=events[a]["details"]["array"], **events[a+1]["details"])
    return grades, head


def analyze(stage, root=DRY):
    require(stage in ("analyze", "recheck"), "public analysis stage")
    source = "execute" if stage == "analyze" else "reference"
    tasks, record, binding, raw = validate(root)
    grades, head = receipts(root, binding)
    model = root/f"blind/{STREAM}"
    weights = weight_ranks(STORE, record["spectra"], record["training"], TRAINED)
    digest = scored.analyze(STREAM, tasks, model, root/f"{source}/{STREAM}", root/stage,
                            read(model/"manifest.json"), grades, weights)
    if stage == "recheck":
        require(archive(root/"analyze", scored.CONTENTS) == digest, "public score mismatch")
        receipt = dict(code=rehearsal_code(), worker=worker_sources(), runner=sha(HERE/"rehearse.sh"), stream=STREAM,
                       training=record["training"], training_seed=TRAINED, prompts=binding,
                       inference=raw, grade_head=head, analysis=digest, tasks=len(tasks),
                       programs=sum(item["outcomes"] for item in grades.values()),
                       labels=len(LABELS), difficulty=sha(root/"difficulty.json"))
        write(TRIAL/"rehearsal.json", receipt)
    print(stage, digest)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("create", "execute", "reference", "analyze", "recheck"))
    stage = cli.parse_args().stage
    if stage == "create":
        create()
    elif stage in ("execute", "reference"):
        grade(stage)
    else:
        analyze(stage)


if __name__ == "__main__":
    main()
