"""Stage the registered producer with no hidden interpreter or ladder."""

from ..isolation import PUBLIC
from ..prepare import require
from . import design
from .producer import Producer

STAGE = (*PUBLIC, "research/llm_rsi/metrics.py",
         *(f"research/llm_rsi/admission/{name}.py" for name in ("__init__", "public", "law")),
         *(f"research/llm_rsi/dependence/{name}.py" for name in ("__init__", "design", "moments", "panels")),
         *(f"research/llm_rsi/exploration/{name}.py" for name in ("__init__", "design", "task", "sample", "train")))


def validate_work(row, last):
    arm = row["arm"]
    work = row["labels"], row["label_tokens"], row["checks"], row["grade_draws"]
    if arm in design.SFT:
        require(work == (14560, 72800, 0, 0), "supervised cost")
        return last
    require(work == (270, 1350, 7200, 0 if arm == "perfect" else 1404000), "feedback cost")
    require(row["previous"] == last, "feedback history reset")
    require(row["scope"] == ("first" if arm in design.LOCAL else "whole"), "feedback scope")
    require(row["eta"] == design.exploration(arm), "exploration rate")
    stat = row["selected"]
    require(row["learned"] == stat["tp"]+stat["fp"], "invalid admission count")
    require(row["target_tokens"] == row["learned"]*(5 if arm in design.WHOLE else 1), "CE scope")
    require(row["selected_valid"] == stat["tp"]+stat["fn"], "selection count")
    return row["selected_valid"]


producer = Producer(design, 5, STAGE, validate_work)


if __name__ == "__main__":
    producer.train()
