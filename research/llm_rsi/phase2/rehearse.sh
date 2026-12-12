#!/usr/bin/env bash
# Separate deployment namespace and random stream. One public large card per input.
set -euo pipefail
umask 077
: "${RSI_ROOT:?named evidence directory}" "${TMPDIR:?private scratch}"
[[ "$(hostname -s)" == bazzite && "$(stat -c %a "$TMPDIR")" == 700 && "$PWD" == "$TMPDIR" ]]
[[ "$RSI_ROOT" == "$HOME/Documents/projects/ai/research/llm_rsi/artifacts/phase2" ]]
export PYTHONPATH="$PWD"
study="$RSI_ROOT/trial1/development"
source="$RSI_ROOT/trial1/trained/3101"
[[ ! -e "$study/blind" && ! -e "$study/blind-repeat" ]]
mkdir "$study"/{blind,blind-repeat,blind-logs}
replica="$(mktemp -d "$TMPDIR/public.XXXXXX")"
trap 'if [[ -d "$replica" ]]; then rm -r -- "$replica"; fi' EXIT
for pass in primary repeat; do
    dest="$study/blind/2902"
    if [[ "$pass" == repeat ]]; then dest="$replica/2902"; fi
    python -B -u - "$study/prompts.npz" "$1" "$source" "$2" "$dest" > "$study/blind-logs/2902.$pass" <<'PY'
from pathlib import Path
import sys

import numpy as np

from research.llm_rsi.phase2.deploy import infer
from research.llm_rsi.phase2.runtime import configure, sha

path, digest, training, bound, dest = sys.argv[1:]
configure("cuda")
if sha(Path(path)) != digest:
    raise ValueError("development prompt digest")
with np.load(path, allow_pickle=False) as table:
    tasks = table["tasks"]
if tasks.shape != (96, 9) or tasks.dtype != np.int16 or ((tasks[:, 1:] > 10).sum(1) != 1).any():
    raise ValueError("development prompts only")
infer(tasks, Path(training), 2902, Path(dest), bound, digest)
PY
    echo "receipt $pass $(tail -n 1 "$study/blind-logs/2902.$pass")"
done
cmp "$study/blind/2902/manifest.json" "$replica/2902/manifest.json"
cp "$replica/2902/manifest.json" "$study/blind-repeat/2902.json"
