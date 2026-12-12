"""One registered opening of the higher-order dependence study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from ..admission.experiment import sources as inherited
from ..lab.runner import Study
from ..records import ROOT, sha
from . import exam, prepare, pressure
from .evaluate import score_seed
from .report import analyze


def sources():
    here = prepare.HERE
    names = [*here.glob("*.py"), here/"CYCLE4.md", here/"BOUNDARY.md", here/"certificate.json",
             here/"run.sh", here/"REVIEW.md", here/"PREFIX.md", *(ROOT/"tests").glob("test_rsi_dependence*.py"),
             here.parent/"feedback"/"growing.py"]
    return {**inherited(), **{str(p.relative_to(ROOT)): sha(p) for p in names}}


def independent_pressure(folder):
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        pool.submit(pressure.run, folder).result()


study = Study(prepare, exam, score_seed, analyze, sources, independent_pressure)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "score", "verify", "replay"))
    getattr(study, cli.parse_args().stage)()
