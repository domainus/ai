"""Stage just the public trainer and isolate it from the checkout and other runs."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from .records import ROOT, RUN

PUBLIC = ("research/__init__.py", "research/polar_opt/__init__.py",
          "research/polar_opt/baselines.py", "research/polar_opt/harness_tier2_lm.py",
          *(f"research/llm_rsi/{name}.py" for name in
            ("__init__", "design", "law", "policy", "public", "records", "train")))


def profile(stage, output, private, seed=None):
    def inside(p):
        return f"(subpath {json.dumps(str(p.resolve()))})"
    # Never allow a worker to read the home directory, checkout or other task data by default.
    forbidden = " ".join(inside(p) for p in (Path.home(), ROOT, private))
    runtime = " ".join(inside(Path(p)) for p in (sys.prefix, sys.base_prefix))
    destinations = [output] if seed is None else [
        output / str(seed), output / f"timing_{seed}.json", output / f"manifest_{seed}.json",
    ]
    writable = " ".join(inside(p) for p in destinations)
    return (f"(version 1)(allow default)(deny network*)"
            f"(deny file-read* file-write* {forbidden})"
            f"(allow file-read* {runtime} {inside(stage)})"
            f"(allow file-read* file-write* {inside(stage / 'tmp')} {writable})"
            f"(deny file-read* file-write* {inside(RUN / 'secret')})")


def worker(output, *args, check_isolation=False):
    output = output.resolve()
    tmp = Path(os.environ["TMPDIR"]).resolve()
    if output != RUN / "training" and not output.is_relative_to(tmp):
        raise ValueError("output must be the public training folder or a private rehearsal")
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
        raise RuntimeError("canonical training requires the macOS process sandbox")
    probe = tmp / "forbidden"
    if output == tmp or probe.is_relative_to(output) or output.is_relative_to(probe):
        raise ValueError("isolation probe would lie inside writable output")
    if args and (len(args) != 4 or args[0] != "--seed" or args[2] != "--steps"):
        raise ValueError("expected --seed INT --steps INT")
    seed = int(args[1]) if args else None
    with tempfile.TemporaryDirectory(dir=tmp) as directory:
        stage = Path(directory)
        (stage / "tmp").mkdir()
        for rel in PUBLIC:
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dest)
        command = ["/usr/bin/sandbox-exec", "-p", profile(stage, output, probe, seed),
                   str(Path(sys.executable).resolve()), "-I", "-B", "-S"]
        setup = ("import sys,runpy; sys.path.insert(0, " + repr(str(stage)) + ");"
                 "sys.path.append(" + repr(sysconfig.get_path("purelib")) + ");")
        if check_isolation:
            probe.mkdir(exist_ok=True)
            (probe / "canary").touch()
            program = """
from pathlib import Path
import importlib.util
if importlib.util.find_spec('research.llm_rsi.exam') is not None:
    raise RuntimeError('private module was importable')
for name in sys.argv[1:]:
    try:
        Path(name).read_bytes()
    except PermissionError:
        continue
    raise RuntimeError('private path was readable')
"""
            command += ["-c", setup + program, str(probe / "canary"), str(ROOT / "RESEARCH_PROGRAM.md")]
        else:
            program = "runpy.run_module('research.llm_rsi.train', run_name='__main__', alter_sys=True)"
            command += ["-c", setup + program, str(output), *map(str, args)]
        env = {"PATH": "/usr/bin:/bin", "HOME": str(stage / "tmp")}
        env.update({k: str(stage / "tmp") for k in ("TMPDIR", "TMP", "TEMP")})
        env.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                     "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE")})
        subprocess.run(command, check=True, cwd=stage, env=env)
