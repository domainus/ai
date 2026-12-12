"""One challenge, two deterministic GPU passes, two independent reserved executions."""

import argparse
from hashlib import sha256
import os
import shutil
import subprocess

import numpy as np

from . import design as d
from . import examiner, journal, teaching_audit
from . import protocol as p
from .custody import (HERE, STORE, TRIAL, archive, committed, deployment, fit_record, inference_receipts,
                      key_metadata, read, require, validate_lock)
from .deploy import panels
from .runtime import save, sha, write

BATCHES = tuple((seed, label) for seed in p.RUNS for label, _ in panels())
PHASES = {
    "issue": ("construct", "difficulty", "issue"),
    "accept": ("accept",),
    **{part: tuple(f"{part}/{seed}/{label}" for seed, label in BATCHES)
       for part in ("execute", "reference")},
    **{part: tuple(f"{part}/{seed}" for seed in p.RUNS)+(f"{part}/family",)
       for part in ("analyze", "recheck")},
    "retire": ("retire",),
}
SCHEDULE = sum(PHASES.values(), ())


def bounds(stage):
    series = PHASES[stage]
    first = SCHEDULE.index(series[0])
    return first, first+len(series)


def enter(stage, base=TRIAL):
    committed(base/"freeze.json")
    if stage != "issue":
        committed(base/"access.jsonl")
    else:
        repo = HERE.parents[2]
        name = str((base/"access.jsonl").relative_to(repo))
        prior = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "HEAD", "--", name],
                                        cwd=repo)
        require(not prior, "already committed challenge")
    binding = sha(base/"freeze.json")
    return journal.enter(base/"access.jsonl", binding, SCHEDULE, *bounds(stage))


def completed(book, name):
    idx = book.schedule.index(name)
    item = book.prior[2*idx+1]
    require(item["operation"] == name and item["event"] == "complete", "prior receipt")
    return item["details"]


def prompts(root, expected):
    path = root/"exam/prompts.npz"
    require(sha(path) == expected, "prompt digest")
    with np.load(path, allow_pickle=False) as f:
        require(f.files == ["tasks"], "unexpected prompt columns")
        x = f["tasks"]
    require(x.shape == (d.HOLDOUT, 9) and x.dtype == np.int16, "prompt layout")
    n = np.count_nonzero(x[:, 1:], axis=1)
    require(np.array_equal(n, np.repeat(p.CELLS, p.PER_CELL)), "ladder")
    return x


def reserve_directory(folder):
    """Outside Git. Losing uncommitted journal bytes cannot re-enable execution."""
    folder.mkdir(mode=0o700, exist_ok=False)
    parent = os.open(folder.parent, os.O_RDONLY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)


def issue(freeze):
    """Run once on the local host. No test entropy read occurs in preflight."""
    require(shutil.disk_usage(STORE).free >= 48 << 30, "local disk")
    lock = read(TRIAL/"producer.json")
    for s in p.RUNS:
        require(fit_record(STORE, s, lock) == freeze["seeds"][str(s)], "producer evidence")
    teaching = {str(s): teaching_audit.verify(STORE, s, freeze) for s in p.RUNS}
    commitment = read(TRIAL/"commitment.json")
    dest = STORE/"exam"
    key_metadata(STORE/"private/challenge")
    require(not os.path.lexists(dest), "spent exam")
    path = dest/"prompts.npz"

    def realize():
        key = (STORE/"private/challenge").read_bytes()
        require(len(key) == commitment["length"] == 32 and
                sha256(key).hexdigest() == commitment["sha256"], "secret commitment")
        seed = int.from_bytes(sha256(b"arithmetic-v1\x00"+key).digest(), "big")
        gen = np.random.Generator(np.random.PCG64(seed))
        tasks = examiner.problems(gen, p.CELLS, p.PER_CELL, p.LARGE)
        require(((tasks[:, 1:] > 10).sum(1) == p.LARGE).all(), "out-of-domain cell")
        save(path, tasks=tasks)
        return dict(prompts=sha(path), tasks=d.HOLDOUT)

    def describe():
        info = dest/"difficulty.json"
        write(info, examiner.describe(prompts(STORE, digest)))
        return dict(difficulty=sha(info))

    def authorize():
        ticket = dest/"ticket.json"
        runtime = {**lock["runtime"], "sources": freeze["worker"]}
        write(ticket, dict(prompts=digest, runtime=runtime, binding=sha(TRIAL/"freeze.json"),
                           runner=sha(HERE/"blind.sh"),
                           weights={s: r["training"] for s, r in freeze["seeds"].items()}))
        return dict(ticket=sha(ticket), teaching=teaching)

    with enter("issue") as book:
        reserve_directory(dest)
        digest = book.call("construct", commitment, realize)["prompts"]
        book.call("difficulty", dict(prompts=digest), describe)
        signed = book.call("issue", dict(prompts=digest, passes=2, models=len(BATCHES)), authorize)
    print("issued", digest, signed["ticket"], book.head, flush=True)


def accept(freeze):
    """Both complete inference archives must be bound before any arithmetic grading."""
    with enter("accept") as book:
        task_hash = completed(book, "construct")["prompts"]
        require(sha(STORE/"exam/ticket.json") == completed(book, "issue")["ticket"], "ticket")
        require(sha(STORE/"exam/difficulty.json") == completed(book, "difficulty")["difficulty"],
                "descriptors")
        require(sha(STORE/"exam/prompts.npz") == task_hash, "prompt binding")
        results = {str(s): deployment(STORE, s, freeze, task_hash) for s in p.RUNS}
        captured = committed(TRIAL/"transport.txt")
        require(results == inference_receipts(captured.decode().splitlines()), "changed GPU receipt")
        results["transport"] = sha256(captured).hexdigest()
        results["public"] = completed(book, "issue")["teaching"]
        book.call("accept", dict(total=len(BATCHES), passes=2), lambda: results)
    print("inference locked", book.head)


def programs(file, label, count):
    with np.load(file, allow_pickle=False) as raw:
        z, greedy = raw["z"], raw["greedy"]
    width = d.POOL if label == "initial" else d.DECISIONS
    require(z.shape == (count, width, 15) and z.dtype == np.uint8
            and greedy.shape == (count, 15) and greedy.dtype == np.uint8, "input program batch")
    return np.concatenate((z, greedy[:, None]), axis=1)


def execute_batch(book, root, stage, tasks, seed, label, source_sha):
    file = root/f"blind/{seed}/{label}.npz"
    require(sha(file) == source_sha, "changed deployment")
    data = programs(file, label, len(tasks))
    details = dict(array=journal.fingerprint(tasks, data), source=source_sha, programs=data.shape[1])
    name = f"{stage}/{seed}/{label}"
    if stage == "reference":
        first = book.prior[2*book.schedule.index(f"execute/{seed}/{label}")]
        require(first["details"] == details, "recheck inputs")
    target = root/stage/str(seed)/f"{label}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    require(not os.path.lexists(target), "existing grade file")

    def perform():
        grader = examiner.integer_stack if stage == "execute" else examiner.reference
        y = grader(tasks, data)
        require(y.shape == data.shape[:2] and y.dtype == np.uint8 and (y <= 3).all(), "labels")
        save(target, labels=y)
        receipt = dict(sha256=sha(target), outcomes=int(y.size))
        if stage == "reference":
            require(receipt == completed(book, f"execute/{seed}/{label}"), "grader disagreement")
        return receipt

    return book.call(name, details, perform)


def precheck(root, source):
    """Hash all inputs before consuming a grader or analysis stage."""
    require(shutil.disk_usage(root).free >= 4 << 30, "local scratch margin")
    names = {"noise.npz", "config.json", *(name+".npz" for name, _ in panels())}
    for seed in p.RUNS:
        require(archive(root/f"blind/{seed}", names) == source[str(seed)], "changed inference")


def execute(stage):
    require(stage in ("execute", "reference"), "grader stage")
    with enter(stage) as book:
        tasks = prompts(STORE, completed(book, "construct")["prompts"])
        raw = completed(book, "accept")
        precheck(STORE, raw)
        reserve_directory(STORE/stage)
        total = 0
        for seed in p.RUNS:
            index = STORE/f"blind/{seed}/manifest.json"
            require(sha(index) == raw[str(seed)], "changed deployment manifest")
            files = read(index)
            for label, _ in panels():
                entry = execute_batch(book, STORE, stage, tasks, seed, label, files[label+".npz"])
                total += entry["outcomes"]
            print(stage, seed, "batches completed", flush=True)
    print("executions", total, book.head)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("issue", "accept", "execute", "reference"))
    stage = cli.parse_args().stage
    lock = read(TRIAL/"freeze.json")
    validate_lock(lock)
    if stage == "issue":
        issue(lock)
    elif stage == "accept":
        accept(lock)
    else:
        execute(stage)


if __name__ == "__main__":
    main()
