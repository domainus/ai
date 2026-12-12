"""One committed opening on frozen projected and ordinary Transformer checkpoints."""

import argparse

from ..conflict.experiment import sources as inherited
from ..lab.runner import Study
from ..prepare import CORES, clean, now, require
from ..records import ROOT, load, sha, write
from . import audit, exam, stress
from .evaluate import score_seed
from .prepare import producer
from .report import analyze, verify_boxes


def sources():
    here = producer.HERE
    names = [*here.glob("*.py"), here/"CYCLE11.md", here/"ORDER.md", here/"FOLD.md", here/"INTERVALS.md", here/"certificate.json",
             here/"run.sh", here/"REVIEW.md", here/"forecast.json", *(ROOT/"tests").glob("test_rsi_ordering*.py")]
    return {**inherited(), **{str(p.relative_to(ROOT)): sha(p) for p in names}}


class RouteStudy(Study):
    def freeze(self):
        head, p = clean(), self.producer
        require(not p.ACCESS.exists(), "exam already opened")
        from .finite import predict
        from .law import certificate
        require(verify_boxes() == predict(), "pre-draw intervals changed")
        require(load(p.HERE/"certificate.json") == certificate(), "ordering tests changed")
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


study = RouteStudy(producer, exam, score_seed, analyze, sources, stress.archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "score", "verify", "replay"))
    stage = cli.parse_args().stage
    getattr(study, stage)()
