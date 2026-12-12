"""One committed opening on frozen projected and ordinary Transformer checkpoints."""

import argparse
import json

from ..censored.experiment import sources as inherited
from ..lab.runner import Study
from ..prepare import CORES, clean, now, require
from ..records import ROOT, digest, load, sha, write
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


def screen(p, record):
    bound = max(r["logit_range_bound"] for r in record["replayed"].values())
    uniform = max(r["pair_log_odds"] for r in record["replayed"].values())
    odds = audit.all_odds(p.TRAINING)
    require(odds <= uniform + 1e-9, "weaker pair bound")
    require(bound < 55 and odds < 30, "inspect numerical risk before opening")
    first = audit.first_screen(p.TRAINING)
    require(first["span"] < 55 and first["odds"] < 30, "first-position range")
    return {"projected": first, "logit_range_bound": bound, "pair_log_odds": odds,
            "uniform_pair_log_odds": uniform}


class PermutationStudy(Study):
    def check_freeze(self):
        super().check_freeze()
        fields = screen(self.producer, load(self.result("training.json")))
        lock = load(self.result("freeze.json"))
        require(all(lock.get(k) == v for k, v in fields.items()), "changed numerical screens")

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
        fields = screen(p, record)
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
