"""Launch each public training seed in a separate directory with no exam access."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np

from ..isolation import PUBLIC, profile
from ..policy import BUDGET, S
from ..prepare import CORES, clean, environment, now, require
from ..records import ROOT, digest, encode, load, manifest, sha, validate, write
from .design import ARMS, INITIAL_COUNT, K, SEEDS, SFT, WARM

HERE = Path(__file__).resolve().parent
RUN = HERE / "artifacts" / "c4"
TRAINING = RUN / "training"
RESULTS = HERE / "results"
ACCESS = HERE / "access.jsonl"
STAGE = (*PUBLIC, "research/llm_rsi/metrics.py",
         *(f"research/llm_rsi/admission/{name}.py" for name in ("__init__", "public", "law")),
         *(f"research/llm_rsi/dependence/{name}.py" for name in
           ("__init__", "design", "task", "moments", "panels", "train")))


def config():
    names = [*STAGE, "research/llm_rsi/isolation.py", "research/llm_rsi/prepare.py",
             "research/llm_rsi/dependence/prepare.py", "research/llm_rsi/dependence/CYCLE4.md"]
    return {"environment": environment(), "seeds": list(SEEDS), "arms": list(ARMS), "generations": K,
            "steps": WARM, "source": {name: sha(ROOT / name) for name in names}}


def worker(output, seed, *, probe=False):
    tmp = Path(os.environ["TMPDIR"]).resolve()
    output = output.resolve()
    require(output == TRAINING or (output != tmp and output.is_relative_to(tmp)), "unknown destination")
    with tempfile.TemporaryDirectory(dir=tmp) as directory:
        stage = Path(directory)
        (stage / "tmp").mkdir()
        for rel in STAGE:
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dest)
        sandbox = profile(stage, output, RUN / "secret", seed)
        program = ("import sys, runpy; sys.path.insert(0, " + repr(str(stage)) + ");"
                   "sys.path.append(" + repr(sysconfig.get_path("purelib")) + ");")
        env = {"PATH": "/usr/bin:/bin", "HOME": str(stage / "tmp")}
        env.update({k: str(stage / "tmp") for k in ("TMPDIR", "TMP", "TEMP")})
        env.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                     "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE")})
        if probe:
            canary = tmp / f"{stage.name}.canary"
            canary.touch(exist_ok=False)
            args = [str(canary), str(ROOT / "RESEARCH_PROGRAM.md")]
            program += """
import importlib.util
from pathlib import Path
for mod in ('research.llm_rsi.exam', 'research.llm_rsi.dependence.evaluate'):
    if importlib.util.find_spec(mod) is not None:
        raise RuntimeError('private module available')
for name in sys.argv[1:]:
    try:
        Path(name).read_bytes()
    except PermissionError:
        continue
    raise RuntimeError('sandbox failed')
"""
        else:
            program += "runpy.run_module('research.llm_rsi.dependence.train', run_name='__main__', alter_sys=True)"
            args = [str(output), str(seed)]
        subprocess.run(["/usr/bin/sandbox-exec", "-p", sandbox, str(Path(sys.executable).resolve()),
                        "-I", "-B", "-S", "-c", program, *args], cwd=stage, check=True, env=env)


def validate_seed(folder, seed):
    files = load(folder / f"manifest_{seed}.json")
    base = folder / str(seed)
    validate(base, files)
    require(load(base/"warm.json")["cost"]["flops"] == WARM*65*3*S, "warm cost")
    expected = {"warm.npz", "warm.json", "initial.npz"}
    max_range = range_bound(base / "initial.npz")
    for arm in ARMS:
        last = INITIAL_COUNT
        for g in range(1, K+1):
            expected.update({f"{arm}/model_{g}.npz", f"{arm}/examples_{g}.npz", f"{arm}/train_{g}.json"})
            max_range = max(max_range, range_bound(base/arm/f"model_{g}.npz"))
            row = load(base / arm / f"train_{g}.json")
            require((row["seed"], row["g"], row["arm"]) == (seed, g, arm), "cell identity")
            sft = arm in SFT
            forward = {str(i): 7200 for i in range(1, 11)}
            forward["10"] += 2340
            require(row["cost"] == {"flops": BUDGET, "backward": {"10": 14560 if sft else 1170},
                                    "forward": {"10": 14560} if sft else forward}, "budget")
            work = (14560, 0, 0) if sft else (270, 7200, 0 if arm == "perfect" else 1404000)
            require((row["labels"], row["checks"], row["grade_draws"]) == work, "non-matrix work")
            if not sft:
                require(row["previous"] == last, "verifier state reset")
                selective = arm.endswith("abstain") or arm == "perfect"
                expected_labels = row["selected"]["tp"]+row["selected"]["fp"] if selective else 900
                require(row["learned"] == expected_labels, "invalid abstention count")
                last = row["selected_valid"]
                require(last == row["selected"]["tp"] + row["selected"]["fn"], "selection count")
    require(files.keys() == expected, "unexpected files")
    return {"hash": digest(encode(files)), "logit_range_bound": max_range}


def range_bound(path):
    with np.load(path, allow_pickle=False) as model:
        w = model["embedding.weight"][:16].astype(float)
        gain = model["norm.weight"].astype(float)
    return float(np.sqrt(w.shape[-1]) * np.linalg.norm((w[:, None]-w[None])*gain, axis=-1).max())


def train_all(folder):
    folder.mkdir(parents=True, exist_ok=False)
    worker(folder, SEEDS[0], probe=True)
    with ThreadPoolExecutor(max_workers=CORES) as pool:
        jobs = [pool.submit(worker, folder, s) for s in SEEDS]
        for job in jobs:
            job.result()
    return {str(s): validate_seed(folder, s) for s in SEEDS}


def train():
    head, spec, start = clean(), config(), now()
    require(not ACCESS.exists() and not RESULTS.exists(), "already run")
    primary = train_all(TRAINING)
    check = train_all(Path(os.environ["TMPDIR"]) / "training-replay")
    require(primary == check and config() == spec and clean() == head, "producer or replay changed")
    RESULTS.mkdir()
    write(RESULTS / "training.json", {"producer": head, "config": spec, "config_sha256": digest(encode(spec)),
          "started": start, "finished": now(), "replayed": primary, "files": manifest(TRAINING)})
    print(f"Cycle 4 training and replay complete: {len(primary)} seeds", flush=True)


def check_training():
    record = load(RESULTS / "training.json")
    require(record["config"] == config() and record["config_sha256"] == digest(encode(config())),
            "training source or configuration mismatch")
    validate(TRAINING, record["files"])
    require({str(s): validate_seed(TRAINING, s) for s in SEEDS} == record["replayed"], "bad training replay")
    return record


if __name__ == "__main__":
    train()
