"""Freeze training, score a single blind exam, verify or reproduce its retired evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np

from .design import DECISIONS, LENGTHS, SEEDS, TRAINED
from .evaluate import score_seed
from .exam import COMMITMENT, append, ladder, opening
from .prepare import (
    CORES, RESULTS, TRAINING, check_training, clean, git, now, require, sources, specification, train_all,
)
from .records import HERE, ROOT, RUN, digest, encode, load, manifest, sha, validate, write
from .report import analyze

ACCESS = HERE / "access.jsonl"
FREEZE = RESULTS / "freeze.json"
SCORED = RUN / "scored"
RECEIPT = RESULTS / "receipt.json"
RELEASE = RESULTS / "ladder_seed.hex"
SUMMARY = RESULTS / "summary.json"


def locked_sources():
    return {**sources(), "research/llm_rsi/run.sh": sha(HERE / "run.sh")}


def freeze():
    head = clean()
    require(not ACCESS.exists(), "exam already opened")
    check_training()
    write(FREEZE, {"producer": head, "utc": now(), "source": locked_sources(),
                   "training_record": sha(RESULTS / "training.json"), "commitment": COMMITMENT,
                   "repetitions": 2})
    print(f"freeze {sha(FREEZE)}. Commit the freeze before scoring.")


def committed(path):
    rel = str(path.relative_to(ROOT))
    return git("rev-parse", "HEAD:" + rel) == git("hash-object", "--", rel)


def check_freeze():
    lock = load(FREEZE)
    require(committed(FREEZE) and committed(RESULTS / "training.json"), "uncommitted freeze")
    require(lock["training_record"] == sha(RESULTS / "training.json"), "altered training receipt")
    require(lock["source"] == locked_sources() and lock["commitment"] == COMMITMENT,
            "changed source or ladder")
    require(lock["repetitions"] == 2, "wrong replication contract")


def evaluate_all(training, folder, log, replica, ops, lengths):
    folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=CORES, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(score_seed, training, folder, log, replica, s, ops, lengths)
                for s in SEEDS]
        for job in jobs:
            job.result()
    records = {}
    for seed in SEEDS:
        files = load(folder / f"manifest_{seed}.json")
        validate(folder / str(seed), files)
        records[str(seed)] = files
    return digest(encode(records))


def check_access(log, training, binding, prompt_hash, archive=None):
    """Validate a complete two-pass transcript, independently of process interleaving."""
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    require([r["event"] for r in rows[:3]] == ["begin", "read_seed", "construct_ladder"]
            and rows[0]["binding"] == binding and rows[1]["expected"] == COMMITMENT,
            "wrong access prelude")
    require([r["event"] for r in rows[-2:]] == ["release_seed", "complete"], "incomplete exam")
    order = [("initial", 0)] + [(arm, g) for arm in TRAINED for g in range(1, len(LENGTHS) + 1)]
    expected = {(r, s): [] for r in ("primary", "recheck") for s in SEEDS}
    hashes = {}
    for row in rows[3:-2]:
        require(row["event"] == "score" and row["prompts"] == 63 and row["prompt_hash"] == prompt_hash,
                "unregistered exam access")
        rep, s, arm, g = (row[k] for k in ("replica", "seed", "arm", "g"))
        expected[rep, s].append((arm, g))
        name = "initial.npz" if g == 0 else f"{arm}/model_{g}.npz"
        require(row["model"] == training["training"]["files"][str(s)][name], "model hash")
        require(row["draws"] == DECISIONS * (1 if g else 1 + len(LENGTHS)), "draw count")
        key = s, arm, g
        if rep == "primary":
            hashes[key] = row["tokens_hash"]
            if archive is not None:
                archive_file = "initial.npz" if g == 0 else f"{arm}_{g}.npz"
                with np.load(archive / str(s) / archive_file, allow_pickle=False) as trace:
                    require(digest(trace["tokens"].tobytes()) == hashes[key], "archived tokens differ")
        else:
            require(hashes.get(key) == row["tokens_hash"], "nonreproducible samples")
    require(all(cells == order for cells in expected.values()), "missing or repeated access")
    return len(rows) - 5


def score():
    head = clean()
    check_freeze()
    record = check_training()
    binding = {"commit": head, "freeze": sha(FREEZE)}
    require(not any(p.exists() for p in (ACCESS, SCORED, SUMMARY, RELEASE, RECEIPT)), "spent exam")
    private = RUN / "secret" / "seed"
    start = now()
    with opening(ACCESS, binding):
        ops, lengths = ladder(private, ACCESS)
        prompt_hash = digest(ops.tobytes() + lengths.tobytes())
        a = evaluate_all(TRAINING, SCORED, ACCESS, "primary", ops, lengths)
        b = evaluate_all(TRAINING, Path(os.environ["TMPDIR"]) / "rescore", ACCESS,
                         "recheck", ops, lengths)
        require(a == b, "evaluation replay differs")
        require(locked_sources() == load(FREEZE)["source"], "producer changed during scoring")
        validate(TRAINING, record["full_manifest"])
        summary = analyze(SCORED)
        append(ACCESS, "release_seed")
        key = private.read_bytes()
        require(digest(key) == COMMITMENT, "changed seed")
        with RELEASE.open("x") as fp:
            fp.write(key.hex() + "\n")
    batches = check_access(ACCESS, record, binding, prompt_hash, SCORED)
    write(SUMMARY, summary)
    write(RECEIPT, {"binding": binding, "started": start, "finished": now(), "batches": batches,
                    "prompt_hash": prompt_hash, "access": sha(ACCESS), "replay_key_file": sha(RELEASE),
                    "summary": sha(SUMMARY), "evaluation": a, "recheck": b,
                    "files": manifest(SCORED)})
    print(f"retired exam {batches} scored batches, summary={sha(SUMMARY)}")


def verify():
    check_freeze()
    record = check_training()
    receipt = load(RECEIPT)
    require(receipt["binding"]["freeze"] == sha(FREEZE) and receipt["access"] == sha(ACCESS),
            "receipt or access log mismatch")
    require(receipt["replay_key_file"] == sha(RELEASE), "released replay metadata mismatch")
    batches = check_access(ACCESS, record, receipt["binding"], receipt["prompt_hash"], SCORED)
    require(receipt["batches"] == batches, "access count mismatch")
    validate(SCORED, receipt["files"])
    by_seed = {str(s): manifest(SCORED / str(s)) for s in SEEDS}
    require(digest(encode(by_seed)) == receipt["evaluation"] == receipt["recheck"], "replay mismatch")
    require(receipt["summary"] == sha(SUMMARY) == digest(encode(analyze(SCORED))), "summary differs")
    print(f"evidence verified: {batches} scoring receipts and {len(by_seed)} paired seeds")


def replay():
    """Replay retired data only, never a second primary run. Keep a separate local access journal."""
    check_freeze()
    expected, receipt = load(RESULTS / "training.json"), load(RECEIPT)
    require(specification() == expected["config"] and sha(RELEASE) == receipt["replay_key_file"],
            "reproduction requires the same runtime and retired ladder")
    tmp = Path(os.environ["TMPDIR"])
    training = tmp / "fresh"
    require(train_all(training) == expected["training"], "training replay differs")
    journals = RUN / "replays"
    journals.mkdir(parents=True, exist_ok=True)
    log = journals / (tmp.name + ".jsonl")
    with opening(log, {"retired_receipt": sha(RECEIPT)}):
        append(log, "read_released_key")
        key = tmp / "retired-seed"
        key.write_bytes(bytes.fromhex(RELEASE.read_text().strip()))
        ops, lengths = ladder(key, log)
        folder = tmp / "evaluation"
        actual = evaluate_all(training, folder, log, "replay", ops, lengths)
        require(actual == receipt["evaluation"], "reproduced scoring files differ")
        require(digest(encode(analyze(folder))) == receipt["summary"], "analysis replay differs")
    print(f"full replay matched. Retired exam access log {log}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    stages = {"freeze": freeze, "score": score, "verify": verify, "replay": replay}
    cli.add_argument("stage", choices=stages)
    stages[cli.parse_args().stage]()
