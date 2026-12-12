"""Validate all budget classes and numerical screens before opening."""

from ..exploration.producer import Producer
from ..hazard.prepare import STAGE as BASE, numeric_screen, validate_work as budget
from ..policy import S
from ..prepare import require
from ..records import digest, encode, load, validate
from . import design

STAGE = (*BASE, *(f"research/llm_rsi/rotation/{name}.py" for name in
                  ("__init__", "design", "task", "law", "panels", "train")))


def validate_work(row, last):
    arm = row["arm"]
    require(arm in design.ARMS, "unregistered arm")
    # All noisy projected arms share the Cycle 6 pulse budget. Keep perfect separate.
    if arm in design.PROJECTED and arm != "perfect":
        row = {**row, "arm": "pulse"}
    return budget(row, last)


class ProjectedProducer(Producer):
    def validate_seed(self, folder, seed):
        files = load(folder / f"manifest_{seed}.json")
        base = folder / str(seed)
        validate(base, files)
        require(load(base/"warm.json")["cost"]["flops"] == self.design.WARM*65*3*S, "warm cost")
        expected = {"warm.npz", "warm.json", "initial.npz"}
        bound, odds = numeric_screen(base/"initial.npz")
        for arm in self.ARMS:
            last = self.design.INITIAL_COUNT
            for g in range(1, self.K+1):
                expected.update({f"{arm}/model_{g}.npz", f"{arm}/examples_{g}.npz", f"{arm}/train_{g}.json"})
                span, pair = numeric_screen(base/arm/f"model_{g}.npz", g if arm in self.design.PROJECTED else 0)
                bound, odds = max(bound, span), max(odds, pair)
                row = load(base/arm/f"train_{g}.json")
                require((row["seed"], row["g"], row["arm"]) == (seed, g, arm), "cell identity")
                last = self.validate_work(row, last)
        require(files.keys() == expected, "training files")
        return {"hash": digest(encode(files)), "logit_range_bound": bound, "pair_log_odds": odds}


producer = ProjectedProducer(design, 7, STAGE, validate_work)


if __name__ == "__main__":
    producer.train()
