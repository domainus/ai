"""Cycle 2 freeze, one logged evaluation with independent replay, and retired-data checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np

from ..design import DECISIONS
from ..exam import append, opening
from ..experiment import committed, locked_sources
from ..prepare import CORES, clean, now, require
from ..records import ROOT, digest, encode, load, manifest, sha, validate, write
from .design import ARMS, K, SEEDS
from .evaluate import COMMITMENT, ladder, score_seed
from .prepare import ACCESS, HERE, RESULTS, RUN, TRAINING, check_training, config, train_all
from .report import analyze

FREEZE = RESULTS / "freeze.json"
SCORED = RUN / "scored"
RECEIPT = RESULTS / "receipt.json"
RELEASE = RESULTS / "ladder_seed.hex"
SUMMARY = RESULTS / "summary.json"


def sources():
    names = [*HERE.glob("*.py"), HERE/"CYCLE2.md", HERE/"NOTES.md", HERE/"LIMITS.md", HERE/"bounds.json", HERE/"run.sh",
             ROOT/"tests/test_rsi_finite.py", ROOT/"tests/test_rsi_persistence.py"]
    return {**locked_sources(), **{str(p.relative_to(ROOT)): sha(p) for p in names}}


def freeze():
    head = clean()
    require(not ACCESS.exists(), "second exam already opened")
    check_training()
    write(FREEZE, {"producer": head, "utc": now(), "source": sources(), "commitment": COMMITMENT,
                   "training": sha(RESULTS/"training.json"), "repetitions": 2})
    print(f"Cycle 2 freeze {sha(FREEZE)}. Commit it before opening.")


def check_freeze():
    lock = load(FREEZE)
    require(committed(FREEZE) and committed(RESULTS/"training.json"), "uncommitted freeze")
    require(lock["training"] == sha(RESULTS/"training.json") and lock["commitment"] == COMMITMENT
            and lock["source"] == sources() and lock["repetitions"] == 2, "changed protocol")


def evaluate_all(training, folder, log, replica, ops, lengths):
    folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=CORES, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(score_seed, training, folder, log, replica, seed, ops, lengths) for seed in SEEDS]
        for task in jobs:
            task.result()
    records = {}
    for s in SEEDS:
        files = load(folder / f"manifest_{s}.json")
        validate(folder / str(s), files)
        records[str(s)] = files
    return digest(encode(records))


def check_access(log, binding, record, prompt_hash, folder):
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    require([r["event"] for r in rows[:3]] == ["begin", "read_seed", "construct_ladder"] and
            rows[0]["binding"] == binding and rows[1]["expected"] == COMMITMENT, "wrong access prelude")
    require([r["event"] for r in rows[-2:]] == ["release_seed", "complete"], "incomplete access log")
    schedule = [("initial", 0)] + [(arm, g) for arm in ARMS for g in range(1, K+1)]
    expected = {(r, s): [] for r in ("primary", "recheck") for s in SEEDS}
    hashes = {}
    for row in rows[3:-2]:
        rep, s, arm, g = (row[key] for key in ("replica", "seed", "arm", "g"))
        require(row["event"] == "score" and row["prompts"] == 63 and row["prompt_hash"] == prompt_hash,
                "mismatched inputs")
        require(row["draws"] == DECISIONS * (1 if g else K+1), "draw count")
        expected[rep, s].append((arm, g))
        name = "initial.npz" if g == 0 else f"{arm}/model_{g}.npz"
        require(row["model"] == record["files"][f"{s}/{name}"], "unexpected checkpoint")
        if rep == "primary":
            key = "initial.npz" if g == 0 else f"{arm}_{g}.npz"
            with np.load(folder / str(s) / key, allow_pickle=False) as raw:
                hashes[s, arm, g] = digest(raw["tokens"].tobytes())
        require(hashes[s, arm, g] == row["tokens_hash"], "wrong token hash")
    require(all(x == schedule for x in expected.values()), "missing or duplicate access")
    return len(rows)-5


def score():
    head = clean()
    check_freeze()
    record = check_training()
    binding = {"commit": head, "freeze": sha(FREEZE)}
    require(not any(p.exists() for p in (ACCESS, SCORED, SUMMARY, RELEASE, RECEIPT)), "spent second exam")
    private = RUN / "secret" / "seed"
    start = now()
    with opening(ACCESS, binding):
        ops, lengths = ladder(private, ACCESS)
        prompt_hash = digest(ops.tobytes() + lengths.tobytes())
        a = evaluate_all(TRAINING, SCORED, ACCESS, "primary", ops, lengths)
        b = evaluate_all(TRAINING, Path(os.environ["TMPDIR"]) / "rescore", ACCESS,
                         "recheck", ops, lengths)
        require(a == b and sources() == load(FREEZE)["source"], "producer or recheck changed")
        validate(TRAINING, record["files"])
        summary = analyze(SCORED)
        append(ACCESS, "release_seed")
        key = private.read_bytes()
        require(digest(key) == COMMITMENT, "changed ladder seed")
        with RELEASE.open("x") as fp:
            fp.write(key.hex() + "\n")
    n = check_access(ACCESS, binding, record, prompt_hash, SCORED)
    write(SUMMARY, summary)
    write(RECEIPT, {"binding": binding, "started": start, "finished": now(), "batches": n,
                    "prompt_hash": prompt_hash, "access": sha(ACCESS), "replay_key_file": sha(RELEASE),
                    "summary": sha(SUMMARY), "evaluation": a, "recheck": b, "files": manifest(SCORED)})
    print(f"retired second exam: {n} batches, summary={sha(SUMMARY)}")


def verify():
    check_freeze()
    record = check_training()
    receipt = load(RECEIPT)
    require(receipt["binding"]["freeze"] == sha(FREEZE) and receipt["access"] == sha(ACCESS)
            and receipt["replay_key_file"] == sha(RELEASE), "receipt or access history changed")
    count = check_access(ACCESS, receipt["binding"], record, receipt["prompt_hash"], SCORED)
    require(count == receipt["batches"], "access count mismatch")
    validate(SCORED, receipt["files"])
    by_seed = {str(s): manifest(SCORED / str(s)) for s in SEEDS}
    require(digest(encode(by_seed)) == receipt["evaluation"] == receipt["recheck"], "recheck mismatch")
    require(receipt["summary"] == sha(SUMMARY) == digest(encode(analyze(SCORED))), "summary changed")
    print(f"Cycle 2 checked {count} scored batches, {len(by_seed)} seeds")


def replay():
    check_freeze()
    receipt = load(RECEIPT)
    expected = load(RESULTS / "training.json")
    require(config() == expected["config"] and receipt["replay_key_file"] == sha(RELEASE),
            "different runtime or released ladder")
    tmp = Path(os.environ["TMPDIR"])
    training = tmp / "fresh"
    require(train_all(training) == expected["replayed"], "training differs")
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
        require(actual == receipt["evaluation"], "different scoring")
        require(digest(encode(analyze(folder))) == receipt["summary"], "different analysis")
    print(f"retired Cycle 2 replay matched. Log {log}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    stages = {"freeze": freeze, "score": score, "verify": verify, "replay": replay}
    cli.add_argument("stage", choices=stages)
    stages[cli.parse_args().stage]()
