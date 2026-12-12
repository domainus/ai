"""Wire the Cycle 5 public checker and the independent OOD interpreter."""

import numpy as np

from . import design, exam, task
from .examiner import Examiner
from .exposure import count_targets


def audit_training(row, examples):
    if row["arm"] in (design.CANDIDATE, "local0"):
        with np.load(examples, allow_pickle=False) as trace:
            row["targets"] = count_targets(trace, row["arm"], row["g"])


def score_seed(*args, **kwargs):
    worker = Examiner(design, "c5", task.valid_programs, exam.oracle_batch, audit_training)
    return worker.score_seed(*args, **kwargs)
