"""One committed opening on frozen projected and ordinary Transformer checkpoints."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ..censored.experiment import sources as inherited
from ..exam import append, opening
from ..lab.runner import Study
from ..policy import deterministic
from ..prepare import CORES, clean, now, require
from ..records import ROOT, digest, encode, load, sha, validate, write
from . import audit, exam
from .evaluate import score_seed
from .prepare import producer, require_archive
from .report import analyze


def sources():
    here = producer.HERE
    names = [*here.glob("*.py"), here/"CYCLE17.md", here/"GATE.md", here/"BOUNDARY.md", here/"DESIGN.md", here/"FORECAST.md",
             here/"certificate.json", here/"forecast.json", here/"run.sh", here/"REVIEW.md",
             *(ROOT/"tests").glob("test_rsi_permutation*.py")]
    return {**inherited(), **{str(p.relative_to(ROOT)): sha(p) for p in names}}


def workspace():
    root = os.environ.get("TMPDIR")
    require(root and Path(root).is_dir() and Path(root).stat().st_mode & 0o077 == 0,
            "need a private TMPDIR, use run.sh")
    return Path(root)


@deterministic
def screen(training, record):
    bound = max(r["logit_range_bound"] for r in record["replayed"].values())
    uniform = max(r["pair_log_odds"] for r in record["replayed"].values())
    odds = audit.all_odds(training)
    require(odds <= uniform + 1e-9, "weaker pair bound")
    require(bound < 55 and odds < 30, "inspect numerical risk before opening")
    first = audit.first_screen(training)
    require(first["span"] < 55 and first["odds"] < 30, "first-position range")
    return {"projected": first, "logit_range_bound": bound, "pair_log_odds": odds,
            "uniform_pair_log_odds": uniform}


class PermutationStudy(Study):
    def check_screens(self, training, record):
        fields = screen(training, record)
        lock = load(self.result("freeze.json"))
        require(all(lock.get(k) == v for k, v in fields.items()), "changed numerical screens")

    def check_freeze(self):
        super().check_freeze()
        self.check_screens(self.producer.TRAINING, load(self.result("training.json")))

    def score(self):
        root = workspace()
        require(not os.path.lexists(root/"rescore"), "rescore destination occupied")
        with TemporaryDirectory(dir=root):
            pass  # Test creation and cleanup before opening the one-shot exam.
        super().score()

    def replay(self):
        with TemporaryDirectory(dir=workspace(), prefix="retired-") as tmp:
            self.replay_at(Path(tmp))

    def replay_at(self, tmp):
        """A retired replay checks its regenerated checkpoints even on a clean checkout."""
        super().check_freeze()
        p = self.producer
        receipt = load(self.result("receipt.json"))
        record = load(self.result("training.json"))
        release = self.result("ladder_seed.hex")
        require(p.config() == record["config"] and receipt["replay_key_file"] == sha(release)
                and digest(encode(p.config())) == record["config_sha256"]
                and receipt["access"] == sha(p.ACCESS)
                and receipt["binding"]["freeze"] == sha(self.result("freeze.json"))
                and receipt["summary"] == sha(self.result("summary.json"))
                and receipt["evaluation"] == receipt["recheck"], "changed retired evidence")
        training, folder = tmp/"fresh", tmp/"evaluation"
        require(p.train_all(training) == record["replayed"], "training differs")
        validate(training, record["files"])
        self.check_screens(training, record)
        journals = p.RUN/"replays"
        journals.mkdir(parents=True, exist_ok=True)
        log = journals/(tmp.name+".jsonl")
        with opening(log, {"retired_receipt": sha(self.result("receipt.json"))}):
            append(log, "read_released_key")
            key = tmp/"retired-seed"
            key.write_bytes(bytes.fromhex(release.read_text().strip()))
            ops, lengths = self.oracle.ladder(key, log)
            prompts = digest(ops.tobytes()+lengths.tobytes())
            require(prompts == receipt["prompt_hash"], "different ladder")
            actual = self.evaluate(training, folder, log, "replay", ops, lengths)
            require(actual == receipt["evaluation"], "different scoring")
            validate(folder, receipt["files"])
            count = self.check_access(receipt["binding"], record, prompts, folder)
            require(count == receipt["batches"], "access count mismatch")
            result = self.analyze(folder, training=training)
            require(digest(encode(result)) == receipt["summary"], "different analysis")
        print(f"Retired replay matched. Log {log}")

    def check_access(self, *args, **kwargs):
        count = super().check_access(*args, **kwargs)
        with self.producer.ACCESS.open() as log:
            rows = map(json.loads, log)
            require(all(r.get("phases") == ["deployment", "reference"] for r in rows if r["event"] == "score"),
                    "missing deployment reservation")
        return count

    def verify(self):
        super().verify()
        key = bytes.fromhex(self.result("ladder_seed.hex").read_text().strip())
        require(len(key) == 32 and digest(key) == self.oracle.COMMITMENT, "released commitment mismatch")

    def freeze(self):
        head, p = clean(), self.producer
        require(not p.ACCESS.exists(), "exam already opened")
        from .certificate import certificate
        from .forecast import check
        require(load(p.HERE/"certificate.json") == certificate(), "permutation certificate changed")
        trial = check()
        require_archive(p.HERE, trial)
        require(trial["paths"] == 4096 and len(trial["cells"]) == 13, "forecast scope")
        record = p.check_training()
        audit.run(p.TRAINING, workers=CORES)
        fields = screen(p.TRAINING, record)
        require(clean() == head, "changed while auditing")
        lock = self.result("freeze.json")
        write(lock, {"producer": head, "utc": now(), "source": self.sources(),
                     "commitment": self.oracle.COMMITMENT, "training": sha(self.result("training.json")),
                     **fields, "repetitions": 2})
        print(f"Freeze {sha(lock)}. Commit it before opening.")


study = PermutationStudy(producer, exam, score_seed, analyze, sources)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "score", "verify", "replay"))
    stage = cli.parse_args().stage
    getattr(study, stage)()
