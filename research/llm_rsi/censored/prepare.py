"""Stage only the public producer and account separately for suggestions and likelihood terms."""

from ..signed.prepare import CalibratedProducer
from ..temporal.prepare import STAGE as BASE
from ..policy import BUDGET
from ..prepare import require
from ..records import ROOT, load, manifest, sha
from . import design, support

STAGE = (*BASE, *(f"research/llm_rsi/parity/{name}.py" for name in
                  ("__init__", "design", "task")),
         *(f"research/llm_rsi/censored/{name}.py" for name in
           ("__init__", "design", "task", "routing", "evidence", "sample", "train")))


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
    require(work == (270-drop, 5*(270-drop), 7200, 0 if arm == "perfect" else 900), "feedback work")
    require(row["calibration_rows"] == 4*drop and row["previous"] == last, "calibration or channel")
    require(row["scope"] == "first" and 0 <= row["selected_valid"] <= 900, "invalid training scope")
    for name, size in (("proposal", 7200), ("selected", 900)):
        counts = [row[name][k] for k in ("tp", "fp", "tn", "fn")]
        require(all(type(v) is int and v >= 0 for v in counts) and sum(counts) == size, "confusion counts")
    native = row["g"] > 1 and arm in ("gradient", "frozen")
    route = "native" if native else design.route(arm)
    digits = {"native": 0, "spread": 1, "reveal": 9, "iid": 8, "same": 1}[route]
    require(row["route"] == route and row["route_draws"] == 900*digits and
            row["permutations"] == 900*int(route in ("spread", "reveal")), "coupling work")
    count = 900
    if arm == "gradient":
        count = 0
    if arm in ("accept", "accept_reveal"):
        count = row["learned"]
    if arm in ("complete", "iid_complete", "stranded"):
        count = row["complete"]
    require(0 <= row["complete"] <= 900 and row["retained"] == count
            and row["score_terms"] == 8*count, "likelihood accounting")
    if arm == "stranded":
        require(count == 0, "unexpected complete list")
    selected = row["selected"]
    require(row["learned"] == row["target_tokens"] == selected["tp"]+selected["fp"], "CE count")
    require(row["selected_valid"] == selected["tp"]+selected["fn"], "feedback count")
    return row["learned"]


def require_archive(here, trial):
    path = here/"artifacts"/"c16"/"forecast"
    require(path.is_dir() and len(trial["files"]) == 22 and manifest(path) == trial["files"],
            "missing or changed original forecast archive")
    support.validate(path, design.FORECAST)


class ForecastProducer(CalibratedProducer):
    """Bind the original forecasts before training. Keep them out of the worker sandbox."""

    def config(self):
        result = super().config()
        for name in ("forecast.json", "forecast.py", "FORECAST.md", "support.py", "decode.py"):
            path = self.HERE/name
            result["source"][str(path.relative_to(ROOT))] = sha(path)
        return result

    def train(self):
        path = self.HERE/"forecast.json"
        require(sha(path) == "4a81c8850e693b6abc0e089a7def5a4d6a0ab5e32597965125da05b2e9a26173",
                "changed registered forecast")
        trial = load(path)
        require(all(sha(self.HERE/name) == digest for name, digest in trial["sources"].items()),
                "changed forecast source")
        require_archive(self.HERE, trial)
        super().train()


producer = ForecastProducer(design, 16, STAGE, validate_work)


if __name__ == "__main__":
    producer.train()
