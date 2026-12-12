"""One committed opening on frozen projected and ordinary Transformer checkpoints."""

import argparse

from ..conditional.experiment import sources as inherited
from ..lab.runner import Study
from ..prepare import CORES, clean, now, require
from ..records import ROOT, digest, load, sha, write
from . import audit, exam, precision, stress
from .evaluate import score_seed
from .prepare import producer, require_archive
from .report import analyze


def sources():
    here = producer.HERE
    names = [*here.glob("*.py"), here/"CYCLE16.md", here/"BOUNDARY.md", here/"DESIGN.md", here/"FORECAST.md",
             here/"certificate.json", here/"forecast.json", here/"run.sh", here/"REVIEW.md", here/"NUMERICAL.md",
             *(ROOT/"tests").glob("test_rsi_censored*.py")]
    return {**inherited(), **{str(p.relative_to(ROOT)): sha(p) for p in names}}


class CensoredStudy(Study):
    def check_freeze(self):
        super().check_freeze()
        precision.check_lock(load(self.result("freeze.json")))

    def verify(self):
        super().verify()
        key = bytes.fromhex(self.result("ladder_seed.hex").read_text().strip())
        require(len(key) == 32 and digest(key) == self.oracle.COMMITMENT, "released commitment mismatch")

    def freeze(self):
        self._lock(False)

    def diagnostic(self):
        self._lock(True)

    def _lock(self, diagnostic):
        head, p = clean(), self.producer
        require(not p.ACCESS.exists(), "exam already opened")
        from .certificate import certificate
        from .forecast import check
        require(load(p.HERE/"certificate.json") == certificate(), "censoring certificate changed")
        trial = check()
        require_archive(p.HERE, trial)
        require(trial["paths"] == 32768 and len(trial["cells"]) == 22, "forecast scope")
        if diagnostic:
            require(sha(self.result("training.json")) == precision.TRAINING, "changed diagnostic training")
        record = p.check_training()
        audit.run(p.TRAINING, workers=CORES)
        bound = max(r["logit_range_bound"] for r in record["replayed"].values())
        uniform = max(r["pair_log_odds"] for r in record["replayed"].values())
        odds = audit.all_odds(p.TRAINING)
        require(odds <= uniform + 1e-9, "weaker pair bound")
        require(bound < 55, "inspect range before opening")
        if not diagnostic:
            require(odds < 30, "inspect numerical risk before opening")
        first = audit.first_screen(p.TRAINING)
        require(first["span"] < 55 and first["odds"] < 30, "first-position range")
        risk = precision.preflight(p, odds, first) if diagnostic else None
        require(clean() == head, "changed while auditing")
        lock = self.result("freeze.json")
        write(lock, {"diagnostic_only": risk, "producer": head, "utc": now(), "source": self.sources(),
                     "commitment": self.oracle.COMMITMENT, "training": sha(self.result("training.json")),
                     "projected": first, "logit_range_bound": bound, "pair_log_odds": odds,
                     "uniform_pair_log_odds": uniform, "repetitions": 2})
        print(f"Freeze {sha(lock)}. Commit it before opening.")


def supplemental(folder):
    return precision.annotate(analyze(folder), folder)


study = CensoredStudy(producer, exam, score_seed, supplemental, sources, stress.archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "diagnostic", "score", "verify", "replay"))
    stage = cli.parse_args().stage
    getattr(study, stage)()
