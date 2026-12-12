"""One committed opening on frozen projected and ordinary Transformer checkpoints."""

import argparse

from ..exploration.experiment import sources as inherited
from ..lab.runner import Study
from ..prepare import CORES, clean, now, require
from ..records import ROOT, sha, write
from . import audit, exam, first_change
from .evaluate import score_seed
from .prepare import producer
from .report import analyze


def sources():
    here = producer.HERE
    names = [*here.glob("*.py"), here/"CYCLE6.md", here/"BOUNDARY.md", here/"certificate.json",
             here/"run.sh", here/"REVIEW.md", first_change.RECORD, *(ROOT/"tests").glob("test_rsi_hazard*.py")]
    return {**inherited(), **{str(p.relative_to(ROOT)): sha(p) for p in names}}


class CalibratedStudy(Study):
    def freeze(self):
        head, p = clean(), self.producer
        require(not p.ACCESS.exists(), "exam already opened")
        record = p.check_training()
        first_change.check()
        audit.run(p.TRAINING, workers=CORES)
        bound = max(r["logit_range_bound"] for r in record["replayed"].values())
        odds = max(r["pair_log_odds"] for r in record["replayed"].values())
        require(bound < 55 and odds < 30, "inspect numerical risk before opening")
        require(clean() == head, "changed while auditing")
        lock = self.result("freeze.json")
        write(lock, {"producer": head, "utc": now(), "source": self.sources(),
                     "commitment": self.oracle.COMMITMENT, "training": sha(self.result("training.json")),
                     "logit_range_bound": bound, "pair_log_odds": odds, "repetitions": 2})
        print(f"Freeze {sha(lock)}. Commit it before opening.")


study = CalibratedStudy(producer, exam, score_seed, analyze, sources)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "score", "verify", "replay"))
    stage = cli.parse_args().stage
    if stage == "verify":
        first_change.check()
    getattr(study, stage)()
