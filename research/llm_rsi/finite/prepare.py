"""Independent C2 producer. Reuse the frozen C1 training kernels and sandbox policy."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from ..isolation import PUBLIC, profile
from ..policy import BUDGET, S
from ..prepare import CORES, clean, environment, now, require
from ..records import ROOT, digest, encode, load, manifest, sha, validate, write
from .design import ARMS, K, SEEDS, WARM_STEPS, mode

HERE = Path(__file__).resolve().parent
RUN = HERE / "artifacts" / "c2"
TRAINING = RUN / "training"
RESULTS = HERE / "results"
ACCESS = HERE / "access.jsonl"
STAGE = (*PUBLIC, *(f"research/llm_rsi/finite/{name}.py" for name in ("__init__", "design", "train")))


def config():
    names = [*STAGE, "research/llm_rsi/isolation.py", "research/llm_rsi/prepare.py",
             "research/llm_rsi/finite/prepare.py", "research/llm_rsi/finite/CYCLE2.md"]
    return {"environment": environment(), "seeds": list(SEEDS), "arms": list(ARMS), "generations": K,
            "steps": WARM_STEPS, "source": {name: sha(ROOT / name) for name in names}}


def worker(output, seed):
    tmp = Path(os.environ["TMPDIR"]).resolve()
    require(output == TRAINING or output.resolve().is_relative_to(tmp), "unregistered destination")
    with tempfile.TemporaryDirectory(dir=tmp) as directory:
        stage = Path(directory)
        (stage / "tmp").mkdir()
        for rel in STAGE:
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dest)
        sandbox = profile(stage, output, RUN / "secret", seed)
        program = ("import sys,runpy; sys.path.insert(0, " + repr(str(stage)) + ");"
                   "sys.path.append(" + repr(sysconfig.get_path("purelib")) + ");"
                   "runpy.run_module('research.llm_rsi.finite.train', run_name='__main__', alter_sys=True)")
        env = {"PATH": "/usr/bin:/bin", "HOME": str(stage / "tmp")}
        env.update({k: str(stage / "tmp") for k in ("TMPDIR", "TMP", "TEMP")})
        env.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                     "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE")})
        subprocess.run(["/usr/bin/sandbox-exec", "-p", sandbox, str(Path(sys.executable).resolve()),
                        "-I", "-B", "-S", "-c", program, str(output), str(seed)], cwd=stage,
                       check=True, env=env)


def validate_seed(folder, seed):
    files = load(folder / f"manifest_{seed}.json")
    base = folder / str(seed)
    validate(base, files)
    require(load(base/"warm.json")["cost"]["flops"] == WARM_STEPS*65*3*S, "warm cost")
    expected = {"warm.npz", "warm.json", "initial.npz"}
    for arm in ARMS:
        last = 450
        for g in range(1, K+1):
            expected.update({f"{arm}/model_{g}.npz", f"{arm}/examples_{g}.npz", f"{arm}/train_{g}.json"})
            row = load(base / arm / f"train_{g}.json")
            require((row["seed"], row["generation"], row["arm"], row["length"], row["mode"]) ==
                    (seed, g, arm, 5, mode(arm, g)), "cell identity")
            sft = arm == "sft"
            forward = {str(i): 7200 for i in range(1, 11)}
            forward["10"] += 2340
            require(row["cost"] == {"flops": BUDGET, "backward": {"10": 14560 if sft else 1170},
                                    "forward": {"10": 14560} if sft else forward}, "budget")
            require((row["labels"], row["verifications"]) == ((14560, 0) if sft else (270, 7200)),
                    "non-matrix work")
            if "drift" in arm:
                require(abs(row["d"] - (3/8 - last / 3600)) < 1e-15, "verifier reset or drift")
                if mode(arm, g).endswith("cap"):
                    peer = "frozen_drift10" if arm.startswith("frozen") else "drift10"
                    for stem in ("model", "examples"):
                        require(files[f"{arm}/{stem}_{g}.npz"] == files[f"{peer}/{stem}_{g}.npz"],
                                "intervention prefixes differ")
                last = row["selected_valid"]
    require(files.keys() == expected, "unexpected files")
    return digest(encode(files))


def train_all(folder):
    folder.mkdir(parents=True, exist_ok=False)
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
    print(f"training and replay complete: {len(primary)} seeds", flush=True)


def check_training():
    record = load(RESULTS / "training.json")
    require(record["config"] == config() and record["config_sha256"] == digest(encode(config())),
            "training source or configuration mismatch")
    validate(TRAINING, record["files"])
    require({str(s): validate_seed(TRAINING, s) for s in SEEDS} == record["replayed"], "bad training replay")
    return record


if __name__ == "__main__":
    train()
