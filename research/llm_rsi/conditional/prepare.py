"""Stage only the public producer and account separately for grading and weighting."""

from ..signed.prepare import CalibratedProducer
from ..temporal.prepare import STAGE as BASE
from ..policy import BUDGET
from ..prepare import require
from ..records import ROOT, load, manifest, sha
from . import design

STAGE = (*BASE, *(f"research/llm_rsi/parity/{name}.py" for name in
                  ("__init__", "design", "task", "lottery", "model")),
         *(f"research/llm_rsi/conditional/{name}.py" for name in
           ("__init__", "design", "task", "credit", "sample", "train")))


def validate_work(row, last):
    arm = row["arm"]
    require(arm in design.ARMS, "unknown training arm")
    work = row["labels"], row["label_tokens"], row["checks"], row["grade_draws"]
    cost = row["cost"]
    require(cost["flops"] == BUDGET, "unmatched budget")
    if arm in design.SFT:
        require(work == (14560, 72800, 0, 0), "supervision budget")
        require(cost["forward"] == cost["backward"] == {"10": 14560}, "supervision cost")
        return last
    drop = 10 if arm in design.PROJECTED else 0
    n = 1170-drop
    forward = {str(k): 7200 for k in range(1, 11)}
    forward["10"] += 2*n+4*drop
    require(cost["forward"] == forward and cost["backward"] == {"10": n}, "dense work")
    require(work == (270-drop, 5*(270-drop), 7200, 0 if arm == "perfect" else 7200), "feedback work")
    require(row["calibration_rows"] == 4*drop and row["previous"] == last, "calibration or channel")
    require(row["scope"] == "first" and 0 <= row["selected_valid"] <= 900, "invalid training scope")
    for name, size in (("proposal", 7200), ("selected", 900)):
        counts = [row[name][k] for k in ("tp", "fp", "tn", "fn")]
        require(all(type(v) is int and v >= 0 for v in counts) and sum(counts) == size, "confusion counts")
    order = 0 if arm == "perfect" else 7200
    coins = 0 if arm in design.UNIT or arm == "quota" else 320
    slots = 0 if arm in design.UNIT else 7200
    require((row["grade_order_slots"], row["weight_draws"], row["weight_order_slots"]) ==
            (order, coins, slots), "private credit accounting")
    active = row["nonzero_weights"]
    require(row["total_weight"] == 7200 and
            (active == 7200 if arm in design.UNIT else active == 900 if arm == "quota"
             else 3600 <= active <= 7200), "weight totals")
    require(row["score_terms"] == 7200 and row["extra_words"] >= 0, "credit or lottery work")
    selected = row["selected"]
    require(row["learned"] == row["target_tokens"] == selected["tp"]+selected["fp"], "CE count")
    require(row["selected_valid"] == selected["tp"]+selected["fn"], "feedback count")
    return row["learned"]


def require_archive(here, trial):
    path = here/"artifacts"/"c15"/"forecast"
    require(path.is_dir() and len(trial["files"]) == 22 and manifest(path) == trial["files"],
            "missing or changed original forecast archive")


class ForecastProducer(CalibratedProducer):
    """Bind the original forecasts before training. Keep them out of the worker sandbox."""

    def config(self):
        result = super().config()
        for name in ("forecast.json", "forecast.py", "FORECAST.md"):
            path = self.HERE/name
            result["source"][str(path.relative_to(ROOT))] = sha(path)
        return result

    def train(self):
        path = self.HERE/"forecast.json"
        require(sha(path) == "789e35a24687d6255e88e6097331903189aa883942cc757b09c36faaf6cd29f3",
                "changed registered forecast")
        trial = load(path)
        require(all(sha(self.HERE/name) == digest for name, digest in trial["sources"].items()),
                "changed forecast source")
        require_archive(self.HERE, trial)
        super().train()


producer = ForecastProducer(design, 15, STAGE, validate_work)


if __name__ == "__main__":
    producer.train()
