"""Launch each public training seed in a separate directory with no exam access."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from ..dependence.prepare import range_bound
from ..isolation import profile
from ..policy import BUDGET, S
from ..prepare import CORES, clean, environment, now, require
from ..records import ROOT, digest, encode, load, manifest, sha, validate, write


class Producer:
    """Launch a fixed roster of public workers, then reproduce and bind all training files."""

    def __init__(self, design, cycle, stage, validate_work):
        self.design = design
        self.SEEDS, self.ARMS, self.K = design.SEEDS, design.ARMS, design.K
        self.HERE = Path(design.__file__).resolve().parent
        self.RUN = self.HERE / "artifacts" / f"c{cycle}"
        self.TRAINING = self.RUN / "training"
        self.RESULTS = self.HERE / "results"
        self.ACCESS = self.HERE / "access.jsonl"
        self.cycle = cycle
        self.stage = stage
        self.validate_work = validate_work

    def config(self):
        names = [*self.stage, "research/llm_rsi/isolation.py", "research/llm_rsi/prepare.py",
                 "research/llm_rsi/dependence/prepare.py", str(Path(__file__).resolve().relative_to(ROOT)),
                 str((self.HERE/"prepare.py").relative_to(ROOT)),
                 str((self.HERE/f"CYCLE{self.cycle}.md").relative_to(ROOT))]
        return {"environment": environment(), "seeds": list(self.SEEDS), "arms": list(self.ARMS),
                "generations": self.K, "steps": self.design.WARM, "source": {p: sha(ROOT/p) for p in names}}

    def worker(self, output, seed, *, probe=False):
        tmp = Path(os.environ["TMPDIR"]).resolve()
        output = output.resolve()
        require(output == self.TRAINING or (output != tmp and output.is_relative_to(tmp)), "unknown destination")
        with tempfile.TemporaryDirectory(dir=tmp) as directory:
            stage = Path(directory)
            (stage / "tmp").mkdir()
            for rel in self.stage:
                dest = stage / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, dest)
            sandbox = profile(stage, output, self.RUN / "secret", seed)
            program = ("import sys, runpy; sys.path.insert(0, " + repr(str(stage)) + ");"
                       "sys.path.append(" + repr(sysconfig.get_path("purelib")) + ");")
            env = {"PATH": "/usr/bin:/bin", "HOME": str(stage / "tmp")}
            env.update({k: str(stage / "tmp") for k in ("TMPDIR", "TMP", "TEMP")})
            env.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                         "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE")})
            if probe:
                canary = tmp / f"{stage.name}.canary"
                canary.touch(exist_ok=False)
                args = [self.HERE.name, str(canary), str(ROOT / "RESEARCH_PROGRAM.md")]
                program += """
import importlib.util
from pathlib import Path
for mod in ('research.llm_rsi.exam', 'research.llm_rsi.'+sys.argv[1]+'.evaluate'):
    if importlib.util.find_spec(mod) is not None:
        raise RuntimeError('private module available')
for name in sys.argv[2:]:
    try:
        Path(name).read_bytes()
    except PermissionError:
        continue
    raise RuntimeError('sandbox failed')
"""
            else:
                program += f"runpy.run_module('research.llm_rsi.{self.HERE.name}.train', run_name='__main__', alter_sys=True)"
                args = [str(output), str(seed)]
            subprocess.run(["/usr/bin/sandbox-exec", "-p", sandbox, str(Path(sys.executable).resolve()),
                            "-I", "-B", "-S", "-c", program, *args], cwd=stage, check=True, env=env)

    def validate_seed(self, folder, seed):
        files = load(folder / f"manifest_{seed}.json")
        base = folder / str(seed)
        validate(base, files)
        require(load(base/"warm.json")["cost"]["flops"] == self.design.WARM*65*3*S, "warm cost")
        expected = {"warm.npz", "warm.json", "initial.npz"}
        max_range = range_bound(base / "initial.npz")
        for arm in self.ARMS:
            last = self.design.INITIAL_COUNT
            for g in range(1, self.K+1):
                expected.update({f"{arm}/model_{g}.npz", f"{arm}/examples_{g}.npz", f"{arm}/train_{g}.json"})
                max_range = max(max_range, range_bound(base/arm/f"model_{g}.npz"))
                row = load(base / arm / f"train_{g}.json")
                require((row["seed"], row["g"], row["arm"]) == (seed, g, arm), "cell identity")
                sft = arm in self.design.SFT
                forward = {str(i): 7200 for i in range(1, 11)}
                forward["10"] += 2340
                require(row["cost"] == {"flops": BUDGET, "backward": {"10": 14560 if sft else 1170},
                                        "forward": {"10": 14560} if sft else forward}, "budget")
                last = self.validate_work(row, last)
        require(files.keys() == expected, "unexpected files")
        return {"hash": digest(encode(files)), "logit_range_bound": max_range}

    def train_all(self, folder):
        folder.mkdir(parents=True, exist_ok=False)
        self.worker(folder, self.SEEDS[0], probe=True)
        with ThreadPoolExecutor(max_workers=CORES) as pool:
            jobs = [pool.submit(self.worker, folder, s) for s in self.SEEDS]
            for job in jobs:
                job.result()
        return {str(s): self.validate_seed(folder, s) for s in self.SEEDS}

    def train(self):
        head, spec, start = clean(), self.config(), now()
        require(not self.ACCESS.exists() and not self.RESULTS.exists(), "already run")
        primary = self.train_all(self.TRAINING)
        check = self.train_all(Path(os.environ["TMPDIR"]) / "training-replay")
        require(primary == check and self.config() == spec and clean() == head, "producer or replay changed")
        self.RESULTS.mkdir()
        write(self.RESULTS / "training.json", {"producer": head, "config": spec, "config_sha256": digest(encode(spec)),
              "started": start, "finished": now(), "replayed": primary, "files": manifest(self.TRAINING)})
        print(f"Cycle {self.cycle} training and replay complete: {len(primary)} seeds", flush=True)

    def check_training(self):
        record = load(self.RESULTS / "training.json")
        require(record["config"] == self.config() and record["config_sha256"] == digest(encode(self.config())),
                "training source or configuration mismatch")
        validate(self.TRAINING, record["files"])
        require({str(s): self.validate_seed(self.TRAINING, s) for s in self.SEEDS} == record["replayed"], "bad training replay")
        return record
