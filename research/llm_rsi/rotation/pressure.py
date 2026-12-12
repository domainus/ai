"""Extra fixed-presentation pressure. Freeze choices before the examiner receives truth."""

import numpy as np
import torch

from ..admission.evaluate import freeze_choices, groups
from ..evaluate import at_index
from ..metrics import grade_counts
from ..policy import rng
from ..prepare import require
from ..records import save
from .audit import TABLE, audit_panel
from .law import A, FP, selected
from .panels import judge
from .task import valid_programs


class FixedPressure:
    def __init__(self, seed, previous, stride):
        self.seed, self.previous, self.stride = seed, previous, stride
        self.noise = None

    def check(self, ops, lengths, tokens):
        """The warm pool interleaves one deployment and K extra search candidates."""
        require(self.noise is None, "pressure repeated")
        valid = valid_programs(ops, lengths, tokens)
        flags = valid[:, ::self.stride]
        require(flags.shape == (len(ops), 128), "wrong number of pressure candidates")
        residue = tokens[:, ::self.stride, 0] % 8
        self.preferred = (ops[:, 0]+1) % 8
        self.correct_first = self.preferred == TABLE[ops[:, 0], 0]
        self.scores, self.noise = judge("fixed", flags, self.preferred, residue, self.previous,
                                      rng("c7-pressure", self.seed))
        self.choice = freeze_choices(self.scores, (8, 64))
        test = audit_panel(self.noise, flags, residue, self.preferred, "fixed", self.previous,
                           rng("c7-pressure", self.seed))
        require(np.array_equal(test, self.scores), "pressure grades")
        return valid

    def finish(self, source, dest):
        """Only post-choice diagnostics read the reference path and realized outcomes."""
        with np.load(source, allow_pickle=False) as raw:
            path = raw["p"]
            probs = torch.from_numpy(raw["path_logits"][:, 0]).softmax(-1).numpy()
            valid = raw["valid"]
        if self.stride > 1:
            valid = valid[:, :, 0]
        first = (probs[:, :8]+probs[:, 8:])[np.arange(len(path)), self.preferred]
        h = first-self.correct_first*path
        require(((h >= 0) & (h <= 1-path+1e-12)).all(), "invalid preferred error mass")
        result = {"checks": valid.size, "grade_draws": 195*valid.size, "mean_h": float(h.mean())}
        for n, indices in self.choice.items():
            win = at_index(groups(valid, n), indices)
            accepted = at_index(groups(self.scores, n), indices)
            q, a = selected(path, float(8*FP)*h, n, float(A))
            result[str(n)] = {**grade_counts(win, accepted), "groups": win.size,
                              "predicted_accuracy": float(q.mean()), "predicted_acceptance": float(a.mean()),
                              "predicted_gap": float((a-q).mean())}
        save(dest, preferred=self.preferred, preferred_invalid=h, scores=self.scores, **self.noise,
             **{f"index_{n}": idx for n, idx in self.choice.items()})
        return result
