"""One primary opening and a fresh-process replica for a precommitted neural study."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from multiprocessing import get_context
import os
from pathlib import Path
from types import ModuleType
from typing import Callable

import numpy as np

from ..design import DECISIONS
from ..exam import append, opening
from ..experiment import committed
from ..prepare import CORES, clean, now, require
from ..records import digest, encode, load, manifest, sha, validate, write


@dataclass(frozen=True)
class Study:
    producer: ModuleType
    oracle: ModuleType
    score_seed: Callable
    analyze: Callable
    sources: Callable
    postprocess: Callable | None = None

    def result(self, name):
        return self.producer.RESULTS / name

    def freeze(self):
        p = self.producer
        head = clean()
        require(not p.ACCESS.exists(), "exam already opened")
        training = p.check_training()
        bound = max(v["logit_range_bound"] for v in training["replayed"].values())
        require(bound < 30, "inspect potential path underflow or saturation before opening")
        lock = self.result("freeze.json")
        write(lock, {"producer": head, "utc": now(), "source": self.sources(),
                     "commitment": self.oracle.COMMITMENT, "training": sha(self.result("training.json")),
                     "logit_range_bound": bound, "repetitions": 2})
        print(f"Freeze {sha(lock)}. Commit it before opening.")

    def check_freeze(self):
        path = self.result("freeze.json")
        lock = load(path)
        training = self.result("training.json")
        require(committed(path) and committed(training), "uncommitted freeze")
        require(lock["training"] == sha(training) and lock["commitment"] == self.oracle.COMMITMENT
                and lock["source"] == self.sources() and lock["repetitions"] == 2, "changed protocol")

    def fingerprint(self, folder):
        files = {}
        for seed in self.producer.SEEDS:
            expected = load(folder/f"manifest_{seed}.json")
            validate(folder/str(seed), expected)
            files[str(seed)] = expected
        if self.postprocess:
            files["pressure"] = manifest(folder/"pressure")
            require(bool(files["pressure"]), "missing pressure evidence")
        return digest(encode(files))

    def evaluate(self, training, dest, log, replica, ops, lengths):
        dest.mkdir()
        with ProcessPoolExecutor(max_workers=CORES, mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(self.score_seed, training, dest, log, replica, s, ops, lengths)
                    for s in self.producer.SEEDS]
            for job in jobs:
                job.result()
        if self.postprocess:
            self.postprocess(dest)
        return self.fingerprint(dest)

    def check_access(self, binding, training, prompt_hash, folder, *, finished=True):
        p = self.producer
        rows = [json.loads(line) for line in p.ACCESS.read_bytes().splitlines()]
        require([r["event"] for r in rows[:3]] == ["begin", "read_seed", "construct_ladder"] and
                rows[0]["binding"] == binding and rows[1]["expected"] == self.oracle.COMMITMENT,
                "wrong access prelude")
        if finished:
            require([r["event"] for r in rows[-2:]] == ["release_seed", "complete"], "incomplete access")
        events = rows[3:-2] if finished else rows[3:]
        schedule = [("initial", 0)] + [(arm, g) for arm in p.ARMS for g in range(1, p.K+1)]
        expected = {(r, s): [] for r in ("primary", "recheck") for s in p.SEEDS}
        hashes = {}
        for row in events:
            require(row["event"] == "score", "unexpected access")
            rep, s, arm, g = (row[key] for key in ("replica", "seed", "arm", "g"))
            require(row["prompts"] == 63 and row["prompt_hash"] == prompt_hash,
                    "mismatched inputs")
            require(row["draws"] == DECISIONS*(1 if g else p.K+1), "draw count")
            expected[rep, s].append((arm, g))
            name = "initial.npz" if g == 0 else f"{arm}/model_{g}.npz"
            require(row["model"] == training["files"][f"{s}/{name}"], "unexpected checkpoint")
            key = s, arm, g
            if rep == "primary":
                filename = "initial.npz" if g == 0 else f"{arm}_{g}.npz"
                with np.load(folder/str(s)/filename, allow_pickle=False) as raw:
                    hashes[key] = digest(raw["tokens"].tobytes())
            require(hashes.get(key) == row["tokens_hash"], "wrong token hash")
        require(all(x == schedule for x in expected.values()), "missing or duplicate access")
        return len(events)

    def score(self):
        head = clean()
        self.check_freeze()
        p = self.producer
        record = p.check_training()
        binding = {"commit": head, "freeze": sha(self.result("freeze.json"))}
        summary, release, receipt = map(self.result, ("summary.json", "ladder_seed.hex", "receipt.json"))
        scored = p.RUN / "scored"
        require(not any(x.exists() for x in (p.ACCESS, scored, summary, release, receipt)), "spent exam")
        private = p.RUN / "secret" / "seed"
        start = now()
        with opening(p.ACCESS, binding):
            ops, lengths = self.oracle.ladder(private, p.ACCESS)
            prompt_hash = digest(ops.tobytes()+lengths.tobytes())
            a = self.evaluate(p.TRAINING, scored, p.ACCESS, "primary", ops, lengths)
            b = self.evaluate(p.TRAINING, Path(os.environ["TMPDIR"])/"rescore", p.ACCESS,
                              "recheck", ops, lengths)
            require(a == b, "independent score replay differed")
            self.check_freeze()
            validate(p.TRAINING, record["files"])
            result = self.analyze(scored)
            encode(result)
            self.check_access(binding, record, prompt_hash, scored, finished=False)
            append(p.ACCESS, "release_seed")
            key = private.read_bytes()
            require(digest(key) == self.oracle.COMMITMENT, "changed ladder seed")
            with release.open("x") as fp:
                fp.write(key.hex()+"\n")
        batches = self.check_access(binding, record, prompt_hash, scored)
        write(summary, result)
        write(receipt, {"binding": binding, "started": start, "finished": now(), "batches": batches,
                        "prompt_hash": prompt_hash, "access": sha(p.ACCESS), "replay_key_file": sha(release),
                        "summary": sha(summary), "evaluation": a, "recheck": b, "files": manifest(scored)})
        print(f"Retired exam, {batches} batches, summary={sha(summary)}")

    def verify(self):
        p = self.producer
        self.check_freeze()
        record = p.check_training()
        receipt = load(self.result("receipt.json"))
        require(receipt["binding"]["freeze"] == sha(self.result("freeze.json"))
                and receipt["access"] == sha(p.ACCESS)
                and receipt["replay_key_file"] == sha(self.result("ladder_seed.hex")), "provenance mismatch")
        scored = p.RUN / "scored"
        count = self.check_access(receipt["binding"], record, receipt["prompt_hash"], scored)
        require(count == receipt["batches"], "access count mismatch")
        validate(scored, receipt["files"])
        require(self.fingerprint(scored) == receipt["evaluation"] == receipt["recheck"], "recheck mismatch")
        require(receipt["summary"] == sha(self.result("summary.json")) == digest(encode(self.analyze(scored))),
                "summary changed")
        print(f"Checked {count} batches, {len(p.SEEDS)} seeds, {len(receipt['files'])} evidence files")

    def replay(self):
        self.check_freeze()
        p = self.producer
        receipt = load(self.result("receipt.json"))
        expected = load(self.result("training.json"))
        release = self.result("ladder_seed.hex")
        require(p.config() == expected["config"] and receipt["replay_key_file"] == sha(release),
                "runtime or released ladder changed")
        tmp = Path(os.environ["TMPDIR"])
        training = tmp / "fresh"
        require(p.train_all(training) == expected["replayed"], "training differs")
        journals = p.RUN / "replays"
        journals.mkdir(parents=True, exist_ok=True)
        log = journals / (tmp.name+".jsonl")
        with opening(log, {"retired_receipt": sha(self.result("receipt.json"))}):
            append(log, "read_released_key")
            key = tmp / "retired-seed"
            key.write_bytes(bytes.fromhex(release.read_text().strip()))
            ops, lengths = self.oracle.ladder(key, log)
            folder = tmp / "evaluation"
            actual = self.evaluate(training, folder, log, "replay", ops, lengths)
            require(actual == receipt["evaluation"], "different scoring")
            require(digest(encode(self.analyze(folder))) == receipt["summary"], "different analysis")
        print(f"Retired replay matched. Log {log}")
