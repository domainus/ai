"""Bind the compact evidence to both completed analyses, then retire the challenge once."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import coupling, extract, journal, opening, panel_check, protocol as p, recount, scored
from . import shuffle_audit, turnover
from .custody import (STORE, TRIAL, archive, committed, deployment, inference_receipts, read,
                      require, validate_lock)
from .runtime import manifest, sha, write

PUBLIC = TRIAL/"results"
FILES = ("tables.npz", "schema.json", "decisions.json", "sources.json")


def transcript(freeze, *, retired=False):
    validate_lock(freeze)
    path = TRIAL/"access.jsonl"
    entries, head = journal.parse(committed(path), sha(TRIAL/"freeze.json"))
    expected = opening.SCHEDULE if retired else opening.SCHEDULE[:-1]
    require(len(entries) == 2*len(expected)
            and tuple(e["operation"] for e in entries[::2]) == expected, "unclosed trial")
    complete = {line["operation"]: line["details"] for line in entries[1::2]}
    reserved = {line["operation"]: line["details"] for line in entries[::2]}
    n = 0
    for seed, label in opening.BATCHES:
        a, b = (f"{stage}/{seed}/{label}" for stage in ("execute", "reference"))
        require(reserved[a] == reserved[b] and complete[a] == complete[b], "different exam passes")
        n += complete[a]["outcomes"]
    require(n == 11080704 and complete["construct"]["tasks"] == 96, "exam totals")
    for label in (*map(str, p.RUNS), "family"):
        require(complete["analyze/"+label] == complete["recheck/"+label], "different analyses")
    return complete, head


def source_record(freeze, rows, head):
    tags = rows["accept"]
    stream = committed(TRIAL/"transport.txt")
    require(sha256(stream).hexdigest() == tags["transport"], "GPU transport digest")
    captured = inference_receipts(stream.decode().splitlines())
    require(tags["public"] == rows["issue"]["teaching"], "teaching receipt")
    provenance = {}
    for s, model in freeze["seeds"].items():
        require(captured[s] == tags[s], "GPU transport changed")
        provenance[s] = dict(training=model["training"], spectra=model["spectra"],
                             audit=model["audit"], teaching=tags["public"][s], inference=tags[s],
                             analysis=rows[f"analyze/{s}"]["archive"])
    return dict(seeds=provenance, binding=sha(TRIAL/"freeze.json"), head=head,
                inference_receipts=tags["transport"], difficulty=rows["difficulty"]["difficulty"],
                prompts=rows["construct"]["prompts"], decisions=rows["analyze/family"]["decisions"])


def inputs(freeze):
    rows, head = transcript(freeze)
    source = source_record(freeze, rows, head)
    tags = rows["accept"]
    for seed in p.RUNS:
        s = str(seed)
        require(deployment(STORE, seed, freeze, rows["construct"]["prompts"]) == tags[s],
                "lost worker")
        for stage in ("execute", "reference"):
            for label, _ in opening.panels():
                grade = rows[f"{stage}/{seed}/{label}"]["sha256"]
                require(sha(STORE/f"{stage}/{seed}/{label}.npz") == grade, "lost grades")
        recorded = rows[f"analyze/{s}"]["archive"]
        for stage in ("analyze", "recheck"):
            require(archive(STORE/stage/s, scored.CONTENTS) == recorded, "analysis archive")
        teacher = archive(STORE/"public-assessment"/s, ("report.json", "labels.npz"))
        require(teacher == tags["public"][s], "teaching archive")
    diags = {stage: sha(STORE/stage/"decisions.json") for stage in ("analyze", "recheck")}
    require(set(diags.values()) == {rows["analyze/family"]["decisions"]}, "trial decision")
    difficulty = STORE/"exam/difficulty.json"
    require(sha(difficulty) == rows["difficulty"]["difficulty"], "difficulty")
    return source, read(difficulty)


def emit(root, sources, tables, decisions):
    root.mkdir(mode=0o700)
    write(root/"sources.json", sources)
    write(root/"schema.json", extract.schema())
    with (root/"decisions.json").open("xb") as f:
        f.write(decisions)
    require(sha(root/"decisions.json") == sources["decisions"], "copied decision")
    with (root/"tables.npz").open("xb") as f:
        np.savez_compressed(f, **tables)
    write(root/"manifest.json", manifest(root))
    summary = recount.verify(root)
    return archive(root, FILES), summary


def pairing(grades, data, seeds=p.RUNS):
    """Compare indices with the closed scalar pass. Row totals cannot certify pairing."""
    expected = (len(seeds), len(extract.CELLS), 96)
    require(data["packed"].shape == (*expected, 16) and data["greedy"].shape == expected,
            "retest layout")
    for i, seed in enumerate(seeds):
        for j, cell in enumerate(extract.CELLS):
            with np.load(grades/str(seed)/(cell.replace("/", "_")+".npz"), allow_pickle=False) as f:
                y = f["labels"]
            require(y.shape == (96, 1409 if j == 0 else 129)
                    and np.array_equal(np.unpackbits(data["packed"][i, j], axis=1), y[:, :128] == 0)
                    and np.array_equal(data["greedy"][i, j], y[:, -1] == 0), "draw order "+cell)


def release(recheck):
    source, difficulty = inputs(read(TRIAL/"freeze.json"))
    data = extract.collect(STORE, difficulty)
    pairing(STORE/"reference", data)
    for j in range(len(extract.CELLS)):
        panel_check.check(data, j)
    decision = (STORE/"analyze/decisions.json").read_bytes()
    if recheck:
        original = archive(PUBLIC, FILES)
        tmp = Path(os.environ["TMPDIR"])
        require(tmp.is_dir() and tmp.stat().st_mode & 0o077 == 0, "private scratch required")
        with TemporaryDirectory(dir=tmp) as work:
            record, summary = emit(Path(work)/"results", source, data, decision)
        require(record == original, "release drift")
    else:
        record, summary = emit(PUBLIC, source, data, decision)
    print(record, json.dumps(summary, sort_keys=True))


def supplements(manifest_hash):
    """Pin compact secondary measurements to the same release in the final journal entry."""
    names = ("pools.json", "shuffle.json", "coupling.json", "turnover.json")
    files = {name: committed(TRIAL/name) for name in names}
    receipts = {name: sha256(data).hexdigest() for name, data in files.items()}
    require(all(json.loads(data)["source"] == manifest_hash for data in files.values()),
            "supplement source")
    require(json.loads(files["shuffle.json"])["pools"] == receipts["pools.json"],
            "shuffle report pool digest")
    return receipts


def evidence(source):
    for file in (*FILES, "manifest.json"):
        committed(PUBLIC/file)
    manifest_hash = archive(PUBLIC, FILES)
    require(read(PUBLIC/"sources.json") == source and sha(PUBLIC/"decisions.json") == source["decisions"]
            and read(PUBLIC/"schema.json") == json.loads(json.dumps(extract.schema())), "source record")
    require(committed(TRIAL/"review.md").strip(), "missing audit record")
    with np.load(PUBLIC/"tables.npz", allow_pickle=False) as f:
        tables = dict(f)
    for j in range(len(extract.CELLS)):
        panel_check.check(tables, j)
    return dict(results=manifest_hash, audit=sha(TRIAL/"review.md"), decision=recount.verify(PUBLIC),
                supplements=supplements(manifest_hash))


def replay_supplements(receipts):
    def match(name, value, **formatting):
        raw = json.dumps(value, allow_nan=False, sort_keys=True, **formatting)+"\n"
        require(sha256(raw.encode()).hexdigest() == receipts[name], name+" replay")

    match("pools.json", shuffle_audit.closed_pools(), separators=(",", ":"))
    exact = shuffle_audit.summarize(PUBLIC, TRIAL/"pools.json", receipts["pools.json"])
    match("shuffle.json", exact, separators=(",", ":"))
    match("coupling.json", coupling.read_table(PUBLIC), indent=2)
    match("turnover.json", turnover.read_table(PUBLIC), indent=2)


def retire():
    lock = read(TRIAL/"freeze.json")
    rows, head = transcript(lock)
    release(True)
    info = evidence(source_record(lock, rows, head))
    replay_supplements(info["supplements"])
    with opening.enter("retire") as book:
        book.call("retire", dict(prior=head), lambda: dict(**info, status="RETIRED"))
    print("retired", book.head, sha(TRIAL/"access.jsonl"))


def verify():
    lock = read(TRIAL/"freeze.json")
    rows, head = transcript(lock, retired=True)
    raw = committed(TRIAL/"access.jsonl").splitlines(keepends=True)
    prior = json.loads(raw[-2])
    require(prior["previous"] == prior["details"]["prior"], "retirement prefix")
    source = source_record(lock, rows, prior["previous"])
    require(rows["retire"] == dict(**evidence(source), status="RETIRED"), "retired evidence")
    print("verified receipts", len(raw), head)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("release", "replay", "retire", "verify"))
    name = cli.parse_args().stage
    if name in ("release", "replay"):
        release(name == "replay")
    elif name == "retire":
        retire()
    else:
        verify()
