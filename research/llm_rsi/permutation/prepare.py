"""Stage only the public producer and account separately for suggestions and likelihood terms."""

from ..signed.prepare import CalibratedProducer
from ..temporal.prepare import STAGE as BASE
from ..policy import BUDGET
from ..prepare import require
from ..records import ROOT, load, manifest, sha
from . import design

STAGE = (*BASE, *(f"research/llm_rsi/censored/{name}.py" for name in
                  ("__init__", "routing", "evidence")),
         *(f"research/llm_rsi/permutation/{name}.py" for name in
           ("__init__", "design", "task", "family", "matching", "cover", "evidence", "sample", "train")))


class Screen:
    """The shared checkpoint validator must also check the SFT deployment projection."""

    __file__ = design.__file__
    K, WARM, SEEDS, ARMS = design.K, design.WARM, design.SEEDS, design.ARMS
    INITIAL_COUNT, PROJECTED = design.INITIAL_COUNT, design.CALIBRATED


def validate_work(row, last):
    arm = row["arm"]
    require(arm in design.ARMS, "unknown training arm")
    work = row["labels"], row["label_tokens"], row["checks"], row["grade_draws"]
    cost = row["cost"]
    require(cost["flops"] == BUDGET, "unmatched budget")
    if arm in design.SFT:
        require(work == (14560, 72800, 0, 0), "supervision budget")
        require(cost["forward"] == cost["backward"] == {"10": 14560}, "supervision cost")
        require(row["deduced"] == (5 if arm == "matching_sft" else 0), "supervised control")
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
    route = "native" if native else design.route(arm, row["g"])
    digits = {"native": 0, "spread": 1, "reveal": 9, "iid": 8, "same": 1}[route]
    require(row["route"] == route and row["route_draws"] == 900*digits and
            row["permutations"] == 900*int(route in ("spread", "reveal")), "coupling work")
    selected = row["selected"]
    passed = selected["tp"]+selected["fp"]
    count = 900
    if arm == "gradient":
        count = 0
    if arm == "pass":
        count = passed
    if arm.endswith("_gate"):
        count = row["complete"]
    require(0 <= row["complete"] <= 900 and row["retained"] == count
            and row["score_terms"] == 8*count, "likelihood accounting")
    if arm in (*design.BALANCED, "raw", "perfect") or (arm in ("frozen", "gradient") and row["g"] == 1):
        require(row["complete"] == 900, "coverage guarantee")
    match = 5 if arm in design.PROJECTED and arm != "separate" else 0
    require(row["matching_arcs"] == match*3*8*128, "matching work")
    require(0 <= row["taught_valid"] <= row["learned"] == row["target_tokens"] <= 900, "target count")
    if arm in ("raw", "gradient"):
        require(row["learned"] == passed and row["taught_valid"] == selected["tp"], "first passing target")
    require(row["selected_valid"] == selected["tp"]+selected["fn"], "feedback count")
    return row["learned"]


def require_archive(here, trial):
    path = here/"artifacts"/"c17"/"forecast"
    require(path.is_dir() and set(trial["files"]) == {a+".npz" for a in design.FORECAST}
            and manifest(path) == trial["files"],
            "missing or changed original forecast archive")


class ForecastProducer(CalibratedProducer):
    """Bind the original forecasts before training. Keep them out of the worker sandbox."""

    def config(self):
        result = super().config()
        for name in ("forecast.json", "forecast.py", "FORECAST.md", "recount.py", "decode.py",
                     "../censored/support.py", "../signed/prepare.py", "../cadence/prepare.py"):
            path = self.HERE/name
            result["source"][str(path.resolve().relative_to(ROOT))] = sha(path)
        return result

    def train(self):
        path = self.HERE/"forecast.json"
        require(sha(path) == "38d44969fe435275866ee51cc2565a0e8e49e6e130f946ea82abb00a1021aac0",
                "changed registered forecast")
        trial = load(path)
        require(all(sha(self.HERE/name) == digest for name, digest in trial["sources"].items()),
                "changed forecast source")
        require_archive(self.HERE, trial)
        super().train()


producer = ForecastProducer(Screen, 17, STAGE, validate_work)


if __name__ == "__main__":
    producer.train()
