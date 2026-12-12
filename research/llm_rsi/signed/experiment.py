"""One committed opening on frozen projected and ordinary Transformer checkpoints."""

import argparse

from ..ordering.experiment import sources as inherited
from ..lab.runner import Study
from ..prepare import CORES, clean, now, require
from ..records import ROOT, load, sha, write
from . import audit, exam, stress
from .evaluate import score_seed
from .prepare import producer
from .report import analyze


def sources():
    here = producer.HERE
    names = [*here.glob("*.py"), here/"CYCLE12.md", here/"MONOPOLY.md", here/"FINITE.md", here/"walk.json",
             here/"run.sh", here/"REVIEW.md", here/"bound.json", here/"trial.json",
             *(ROOT/"tests").glob("test_rsi_signed*.py")]
    return {**inherited(), **{str(p.relative_to(ROOT)): sha(p) for p in names}}


class SignedStudy(Study):
    def freeze(self):
        head, p = clean(), self.producer
        require(not p.ACCESS.exists(), "exam already opened")
        from .bound import certificate
        from .simulate import check
        require(load(p.HERE/"bound.json") == certificate(), "signed margin certificate changed")
        trial = check()
        require(trial["passed"] and trial["paths"] == 2**17 and trial["steps"] == 1024,
                "critical simulation failed")
        record = p.check_training()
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


study = SignedStudy(producer, exam, score_seed, analyze, sources, stress.archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "score", "verify", "replay"))
    stage = cli.parse_args().stage
    getattr(study, stage)()
