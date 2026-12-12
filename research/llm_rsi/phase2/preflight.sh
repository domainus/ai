#!/usr/bin/env bash
# Pre-issue only. This worker contains the same eight Python modules as inference.
set -euo pipefail
umask 077
: "${RSI_ROOT:?named evidence directory}" "${TMPDIR:?private scratch}"
[[ "$(hostname -s)" == bazzite && "$(stat -c %a "$TMPDIR")" == 700 && "$PWD" == "$TMPDIR" ]] || exit 1
[[ "$RSI_ROOT" == "$HOME/Documents/projects/ai/research/llm_rsi/artifacts/phase2" ]] || exit 1
export PYTHONPATH="$PWD"
python -B -u - "$RSI_ROOT/trial1" "$TMPDIR" <<'PY'
import json
from pathlib import Path
import shutil
import sys
import torch

from research.llm_rsi.phase2 import protocol
from research.llm_rsi.phase2.deploy import panels
from research.llm_rsi.phase2.model import Shape
from research.llm_rsi.phase2.runtime import configure, environment, restore, sha
from research.llm_rsi.phase2.views import JUDGES

root, tmp = map(Path, sys.argv[1:])
configure("cuda")
for folder in ("issued", "blind", "blind-repeat", "blind-logs"):
    path = root/folder
    if path.exists() or path.is_symlink():
        raise RuntimeError("nonempty trial namespace")
names = [(path, Shape()) for _, path in panels()]
names += [(f"judge{j}.npz", shape) for j, shape in enumerate(JUDGES)]
records = []
for seed in protocol.RUNS:
    source = root/f"trained/{seed}"
    here = source/"manifest.json"
    bound = sha(here)
    if bound != sha(root/f"repeats/{seed}.json"):
        raise ValueError("training replay")
    files = json.loads(here.read_bytes())
    for name, shape in names:
        f = source/name
        if f.is_symlink() or sha(f) != files[name]:
            raise ValueError("altered checkpoint")
        model = restore(f, shape, "cuda")
        torch.cuda.synchronize()
        del model
    records.append(dict(seed=seed, training=bound, restored=len(names)))
    print("loaded", seed, len(names), flush=True)
space = [shutil.disk_usage(p).free for p in (root, tmp)]
if space[0] < 52 << 30 or space[1] < 6 << 30:
    raise RuntimeError("inadequate space")
print(json.dumps(dict(runtime=environment("cuda"), seeds=records, bytes_free=space,
                     runner=sha(Path("research/llm_rsi/phase2/preflight.sh")),
                     inference=sha(Path("research/llm_rsi/phase2/blind.sh"))), sort_keys=True))
PY
