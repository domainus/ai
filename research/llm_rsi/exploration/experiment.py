"""Commit a single opening, bind training and reconstruct the registered decision."""

import argparse

from ..dependence.experiment import sources as inherited
from ..lab.runner import Study
from ..records import ROOT, sha
from . import audit, exam
from .evaluate import score_seed
from .prepare import producer
from .report import analyze


def sources():
    here = producer.HERE
    names = [*here.glob("*.py"), here/"CYCLE5.md", here/"BOUNDARY.md", here/"certificate.json",
             here/"run.sh", here/"REVIEW.md", *(ROOT/"tests").glob("test_rsi_exploration*.py")]
    return {**inherited(), **{str(p.relative_to(ROOT)): sha(p) for p in names}}


study = Study(producer, exam, score_seed, analyze, sources)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "score", "verify", "replay"))
    stage = cli.parse_args().stage
    if stage == "freeze":
        audit.run(producer.TRAINING)
    getattr(study, stage)()
