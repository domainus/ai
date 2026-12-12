"""Primary and retired runs of the copied-judgment experiment."""

import argparse

from ..experiment import locked_sources
from ..lab.runner import Study
from ..records import ROOT, sha
from . import exam, prepare, pressure
from .evaluate import score_seed
from .report import analyze


def sources():
    here = prepare.HERE
    names = [*here.glob("*.py"), *(here.parent/"lab").glob("*.py"),
             here/"CYCLE3.md", here/"BOUNDARY.md", here/"brackets.json", here/"run.sh", here/"REVIEW.md",
             *(ROOT/"tests").glob("test_rsi_admission*.py")]
    return {**locked_sources(), **{str(p.relative_to(ROOT)): sha(p) for p in names}}


study = Study(prepare, exam, score_seed, analyze, sources, pressure.run)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "score", "verify", "replay"))
    getattr(study, cli.parse_args().stage)()
