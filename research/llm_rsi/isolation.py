"""Launch the public trainer in a separate macOS sandbox. Fail closed elsewhere."""

import json
import os
from pathlib import Path
import subprocess
import sys

from .records import HERE, ROOT, RUN


def profile(output, private):
    # Workers may only read their own public output, never the evaluator or prior exam data.
    def inside(p):
        return f"(subpath {json.dumps(str(p.resolve()))})"
    allowed = inside(output)
    protected = " ".join(inside(p) for p in (
        HERE / "artifacts", HERE / "results", HERE / "exam.py", HERE / "access.jsonl",
        HERE / "evaluate.py", HERE / "report.py", private,
    ))
    return (f"(version 1)(allow default)(deny network*)"
            f"(deny file-write* {inside(ROOT)})(deny file-read* {protected})"
            f"(allow file-read* file-write* {allowed})")


def worker(output, *args, check_isolation=False):
    output = output.resolve()
    tmp = Path(os.environ["TMPDIR"]).resolve()
    if output != RUN / "training" and not output.is_relative_to(tmp):
        raise ValueError("output must be the public training folder or a private rehearsal")
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
        raise RuntimeError("canonical training requires the macOS process sandbox")
    probe = tmp / "forbidden"
    if output == tmp or probe.is_relative_to(output):
        raise ValueError("isolation probe would lie inside writable output")
    command = ["/usr/bin/sandbox-exec", "-p", profile(output, probe), sys.executable, "-B"]
    if check_isolation:
        probe.mkdir(exist_ok=True)
        (probe / "canary").touch()
        program = """
from pathlib import Path
import sys
for name in sys.argv[1:]:
    try:
        Path(name).read_bytes()
    except PermissionError:
        continue
    raise RuntimeError('private path was readable')
"""
        # Only the synthetic canary is used by this check.
        command += ["-c", program, str(probe / "canary")]
    else:
        command += ["-m", "research.llm_rsi.train", str(output), *map(str, args)]
    env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "TEMP", "TMP")}
    env.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                 "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE")})
    subprocess.run(command, check=True, cwd=ROOT, env=env)
