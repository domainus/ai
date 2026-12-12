"""Cost and provenance checks before opening any test data."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from .design import LENGTHS, PILOTS, SEEDS, TRAINED
from .isolation import PUBLIC, worker
from .policy import BUDGET, S, SHAPE
from .records import HERE, ROOT, RUN, digest, encode, load, manifest, sha, validate, write

RESULTS = HERE / "results" / "c1"
TRAINING = RUN / "training"
PLAN = ("CYCLE1.md", "AMENDMENT.md", "THEORY.md", "certificate.json", "CHECKS.md")
CORES = 4
TRAIN_SOURCE = (*PUBLIC, "research/llm_rsi/isolation.py", "research/llm_rsi/prepare.py")


def require(check, message):
    if not check:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


def clean():
    require(not git("status", "--porcelain", "--untracked-files=all"), "clean commit required")
    return git("rev-parse", "HEAD")


def environment():
    return {"python": sys.version, "machine": platform.machine(), "system": platform.platform(),
            "packages": {name: importlib.metadata.version(name)
                         for name in ("torch", "numpy", "sympy")},
            "executable_sha256": sha(Path(sys.executable).resolve()),
            "worker_threads": 1, "concurrency": CORES, "backend": "cpu-fp32-sdpa-math"}


def sources(training_only=False):
    names = set(TRAIN_SOURCE) | {f"research/llm_rsi/{name}" for name in PLAN}
    if not training_only:
        names |= {str(p.relative_to(ROOT)) for p in HERE.glob("*.py")}
        names |= {str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("test_llm_rsi*.py")}
    return {k: sha(ROOT / k) for k in sorted(names)}


def specification():
    return {"shape": asdict(SHAPE), "seeds": list(SEEDS), "arms": list(TRAINED),
            "curriculum": list(LENGTHS), "dense_flops_per_generation": BUDGET,
            "public_code_and_plan": sources(True), "environment": environment()}


def selected_steps(folder):
    pilot = load(folder / "pilot.json")
    require(set(pilot["seeds"]) == set(map(str, PILOTS)), "pilot roster")
    curves = np.array([pilot["seeds"][str(s)]["curve"] for s in PILOTS])
    require(curves.shape == (3, 32) and np.all((curves >= 0) & (curves <= 1)), "pilot curves")
    avg = curves.mean(axis=0)
    require(np.array_equal(avg, pilot["mean"]), "pilot aggregation")
    steps = int(np.argmin(abs(avg - .35)) + 1) * 8
    require(steps == pilot["steps"], "unregistered warm start")
    return steps


def validate_seed(folder, seed, steps):
    sub = folder / str(seed)
    files = load(folder / f"manifest_{seed}.json")
    expected = {"initial.npz", "warm.npz", "warm.json"}
    for arm in TRAINED:
        for g in range(1, len(LENGTHS) + 1):
            expected.update(f"{arm}/{stem}_{g}.{ext}" for stem, ext in
                            [("model", "npz"), ("examples", "npz"), ("train", "json")])
    require(files.keys() == expected, "wrong set of training files")
    validate(sub, files)
    warm = load(sub / "warm.json")
    require(len(warm["loss"]) == steps and warm["cost"]["flops"] == 3 * steps * 65 * S,
            "warm start differs")
    for arm in TRAINED:
        for g, length in enumerate(LENGTHS, 1):
            row = load(sub / arm / f"train_{g}.json")
            require((row["seed"], row["arm"], row["generation"], row["length"]) ==
                    (seed, arm, g, length), "wrong training cell")
            fwd = {str(t): 7200 for t in range(1, 11)}
            fwd["10"] += 2340
            sft = arm == "sft"
            require(row["cost"] == {"forward": {"10": 14560} if sft else fwd,
                                    "backward": {"10": 14560 if sft else 1170}, "flops": BUDGET},
                    "training budget mismatch")
            require((row["labels"], row["verifications"]) == ((14560, 0) if sft else (270, 7200)),
                    "wrong label or verifier count")
    for arm in ("cap", "drift_cap", "frozen_drift_cap"):
        require(files[f"{arm}/model_1.npz"] == files["frozen_cap/model_1.npz"],
                "same-input controls differ")
    return files


def train_all(folder):
    worker(folder, check_isolation=True)
    worker(folder)
    steps = selected_steps(folder)
    with ThreadPoolExecutor(max_workers=CORES) as pool:
        futures = [pool.submit(worker, folder, "--seed", s, "--steps", steps) for s in SEEDS]
        for future in futures:
            future.result()
    files = {str(s): validate_seed(folder, s, steps) for s in SEEDS}
    return {"steps": steps, "pilot": sha(folder / "pilot.json"), "files": files}


def train():
    head, spec = clean(), specification()
    require(not (HERE / "access.jsonl").exists(), "the exam has already opened")
    require(not TRAINING.exists() and not (RESULTS / "training.json").exists(), "existing run")
    spec_sha = digest(encode(spec))
    RESULTS.mkdir(parents=True, exist_ok=True)
    start = now()
    primary = train_all(TRAINING)
    clone = train_all(Path(os.environ["TMPDIR"]) / "training-replay")
    require(primary == clone, "fresh-process training replay differs")
    require(clean() == head and specification() == spec, "training source changed")
    write(RESULTS / "training.json", {"producer": head, "started": start, "finished": now(),
          "config": spec, "config_sha256": spec_sha, "training": primary,
          "replay_sha256": digest(encode(clone)), "full_manifest": manifest(TRAINING)})
    print(f"training verified config={spec_sha}")


def check_training():
    record = load(RESULTS / "training.json")
    require(record["config"] == specification(), "different producer, plan or runtime")
    require(digest(encode(record["config"])) == record["config_sha256"], "configuration hash")
    validate(TRAINING, record["full_manifest"])
    steps = selected_steps(TRAINING)
    rebuilt = {"steps": steps, "pilot": sha(TRAINING / "pilot.json"),
               "files": {str(s): validate_seed(TRAINING, s, steps) for s in SEEDS}}
    require(rebuilt == record["training"] and digest(encode(rebuilt)) == record["replay_sha256"],
            "unverified primary or replay")
    return record


if __name__ == "__main__":
    train()
