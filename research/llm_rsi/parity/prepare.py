"""Stage only the public producer and account separately for grading and weighting."""

from ..signed.prepare import CalibratedProducer
from ..temporal.prepare import STAGE as BASE
from ..policy import BUDGET
from ..prepare import require
from . import design

STAGE = (*BASE, *(f"research/llm_rsi/parity/{name}.py" for name in
                  ("__init__", "law", "design", "task", "lottery", "model", "sample", "train")))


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
    order = 0 if arm in ("perfect", "fresh", "fresh_quota") else 7200
    coins = {"drop": 7200, "slate": 900, "shuffle": 900}.get(arm, 0)
    slots = 7200 if arm in (*design.QUOTA, "shuffle") else 0
    require((row["grade_order_slots"], row["weight_draws"], row["weight_order_slots"]) ==
            (order, coins, slots), "private credit accounting")
    bound = 7200 if arm not in ("slate", "drop", "shuffle") else 57600
    require(0 <= row["nonzero_weights"] <= 7200 and 0 <= row["total_weight"] <= bound and
            (row["nonzero_weights"] == row["total_weight"] == 7200 if arm in
             ("signed", "signed75", "fresh", "gradient") else row["nonzero_weights"]*8 == row["total_weight"])
            and (arm not in design.QUOTA or row["total_weight"] == 7200), "weight totals")
    require(row["score_terms"] == 7200 and row["extra_words"] >= 0, "credit or lottery work")
    selected = row["selected"]
    require(row["learned"] == row["target_tokens"] == selected["tp"]+selected["fp"], "CE count")
    require(row["selected_valid"] == selected["tp"]+selected["fn"], "feedback count")
    return row["learned"]


producer = CalibratedProducer(design, 14, STAGE, validate_work)


if __name__ == "__main__":
    producer.train()
