"""Collect the mandatory pre-issue receipts. No challenge seed or outcomes are read."""

import ast
import json
import shutil
import subprocess

from . import dryrun, protocol as p, scored
from .custody import (HERE, RECEIPTS, STORE, TRIAL, archive, code_index, committed, fit_record,
                      key_metadata, local_runtime, read, require, verify_code, worker_sources)
from .runtime import sha, write


def fit_stream(lines, seeds, runtime):
    require(len(lines) == 1+5*len(seeds) and lines[0].startswith("runtime ")
            and ast.literal_eval(lines[0][8:]) == runtime, "fit environment or length")
    for i, (seed, record) in enumerate(seeds.items()):
        start, first, clean, second, end = lines[1+5*i:6+5*i]
        require(start.startswith(f"training {seed} ") and clean.startswith(f"clean process {seed} ")
                and end.startswith(f"matched {seed} "), "fit order or confirmation")
        for stage, line in zip(("fit", "repeat"), (first, second), strict=True):
            log = record["log"][stage]
            parts = line.split()
            require(len(parts) == 7 and parts[:4] == ["complete", seed, record["training"], "seconds"]
                    and parts[5:] == ["reserved", str(log["bytes"])]
                    and float(parts[4]) == log["seconds"] > 0, "fit stdout mismatch")


def audit_stream(lines, seeds):
    expected = []
    for seed, r in seeds.items():
        expected.extend([f"audited {seed} {r['training']} {r['audit']}",
                         f"spectra {seed} 1651 {r['spectra']}"])
    require(lines == expected, "audit stdout mismatch")


def gpu_screen(lines, seeds, runtime):
    require(lines[:-1] == [f"loaded {seed} 49" for seed in seeds], "incomplete GPU preflight")
    data = json.loads(lines[-1])
    rows = [dict(seed=int(s), training=r["training"], restored=49) for s, r in seeds.items()]
    require(data["seeds"] == rows and data["runtime"] == {**runtime, "sources": worker_sources()}
            and data["runner"] == sha(HERE/"preflight.sh")
            and data["inference"] == sha(HERE/"blind.sh"), "GPU preflight mismatch")
    root, temporary = data["bytes_free"]
    require(root >= 52 << 30 and temporary >= 6 << 30, "GPU disk")
    return sum(r["restored"] for r in rows)


def rehearsal(root, receipt):
    tasks, fit, prompts, raw = dryrun.validate(root)
    grades, head = dryrun.receipts(root, prompts)
    require(receipt["worker"] == worker_sources() and receipt["runner"] == sha(HERE/"rehearse.sh")
            and receipt["code"] == dryrun.rehearsal_code()
            and receipt["stream"] == dryrun.STREAM and receipt["training_seed"] == dryrun.TRAINED
            and receipt["training"] == fit["training"] and receipt["prompts"] == prompts
            and receipt["tasks"] == len(tasks) == 96 and receipt["labels"] == len(grades) == 46
            and receipt["difficulty"] == sha(root/"difficulty.json")
            and receipt["fixture_layout"] == dryrun.package(root)
            and receipt["inference"] == raw and receipt["grade_head"] == head
            and receipt["programs"] == sum(g["outcomes"] for g in grades.values()) == 692544,
            "development rehearsal")
    for stage in ("execute", "reference"):
        for name, grade in grades.items():
            require(sha(root/f"{stage}/{dryrun.STREAM}/{name}.npz") == grade["sha256"],
                    "changed public grades")
    for stage in ("analyze", "recheck"):
        require(archive(root/stage, scored.CONTENTS) == receipt["analysis"], "public analysis")


def local_screen():
    key_metadata(STORE/"private/challenge")
    require(shutil.disk_usage(STORE).free >= 48 << 30, "local disk")
    for path in (TRIAL/"access.jsonl", TRIAL/"transport.txt", STORE/"exam", STORE/"blind",
                 STORE/"blind-repeat", STORE/"execute", STORE/"reference", STORE/"analyze",
                 STORE/"recheck"):
        require(not path.exists() and not path.is_symlink(), "prior test material")


def build():
    local_screen()
    repo = HERE.parents[2]
    code = code_index()
    for key in code:
        committed(repo/key)
    captured = {key: committed(TRIAL/key).decode().splitlines() for key in RECEIPTS}
    producer = read(TRIAL/"producer.json")
    seeds = {str(s): fit_record(STORE, s, producer) for s in p.RUNS}
    require(len({r["training"] for r in seeds.values()}) == len(p.RUNS), "repeated seed evidence")
    fit_stream(captured["fit-stdout.txt"], seeds, producer["runtime"])
    audit_stream(captured["audit-stdout.txt"], seeds)
    total = gpu_screen(captured["preflight.txt"], seeds, producer["runtime"])
    rehearsal(dryrun.DRY, read(TRIAL/"rehearsal.json"))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    lock = dict(revision=revision, code=code, worker=worker_sources(), seeds=seeds,
                receipts={k: sha(TRIAL/k) for k in RECEIPTS}, local=local_runtime(), restored=total)
    verify_code(lock)
    return lock


if __name__ == "__main__":
    require(not (STORE/"public-assessment").exists(), "premature public assessment")
    path = TRIAL/"freeze.json"
    write(path, build())
    print("frozen", sha(path))
