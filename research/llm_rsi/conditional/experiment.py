"""One committed opening on frozen projected and ordinary Transformer checkpoints."""

import argparse

from ..parity.experiment import sources as inherited
from ..lab.runner import Study
from ..prepare import CORES, clean, now, require
from ..records import ROOT, load, sha, write
from . import audit, exam, stress
from .evaluate import score_seed
from .prepare import producer, require_archive
from .report import analyze


def sources():
    here = producer.HERE
    names = [*here.glob("*.py"), here/"CYCLE15.md", here/"BOUNDARY.md", here/"DESIGN.md", here/"FORECAST.md",
             here/"certificate.json", here/"forecast.json", here/"run.sh", here/"REVIEW.md",
             *(ROOT/"tests").glob("test_rsi_conditional*.py")]
    return {**inherited(), **{str(p.relative_to(ROOT)): sha(p) for p in names}}


class ConditionalStudy(Study):
    def freeze(self):
        head, p = clean(), self.producer
        require(not p.ACCESS.exists(), "exam already opened")
        from .certificate import certificate
        from .forecast import check
        require(load(p.HERE/"certificate.json") == certificate(), "allocation certificate changed")
        trial = check()
        require_archive(p.HERE, trial)
        require(trial["paths"] == 32768 and len(trial["cells"]) == 22, "forecast scope")
        record = p.check_training()
        audit.run(p.TRAINING, workers=CORES)
        bound = max(r["logit_range_bound"] for r in record["replayed"].values())
        odds = max(r["pair_log_odds"] for r in record["replayed"].values())
        require(bound < 55 and odds < 30, "inspect numerical risk before opening")
        first = audit.first_screen(p.TRAINING)
        require(first["span"] < 55 and first["odds"] < 30, "first-position range")
        require(clean() == head, "changed while auditing")
        lock = self.result("freeze.json")
        write(lock, {"producer": head, "utc": now(), "source": self.sources(),
                     "commitment": self.oracle.COMMITMENT, "training": sha(self.result("training.json")),
                     "projected": first, "logit_range_bound": bound, "pair_log_odds": odds, "repetitions": 2})
        print(f"Freeze {sha(lock)}. Commit it before opening.")


study = ConditionalStudy(producer, exam, score_seed, analyze, sources, stress.archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "score", "verify", "replay"))
    stage = cli.parse_args().stage
    getattr(study, stage)()
