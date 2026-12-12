#!/usr/bin/env bash
# Inference only. Both processes read exactly the same locked source and FP32 model files.
set -euo pipefail
umask 077
: "${RSI_ROOT:?named evidence directory}" "${TMPDIR:?private scratch}"
[[ "$(hostname -s)" == bazzite && "$(stat -c %a "$TMPDIR")" == 700 && "$PWD" == "$TMPDIR" ]]
export PYTHONPATH="$PWD"
study="$RSI_ROOT/trial1"
issued="$study/issued"
ticket="$issued/ticket.json"
prompts="$issued/prompts.npz"
[[ "$(sha256sum "$ticket" | cut -d' ' -f1)" == "$1" ]]
sha256sum "$prompts"
python -B - "$ticket" "$prompts" <<'PY'
import json
import sys
from pathlib import Path
from research.llm_rsi.phase2.runtime import configure, environment, sha

configure("cuda")
ticket = json.loads(Path(sys.argv[1]).read_bytes())
if (sha(Path(sys.argv[2])) != ticket["prompts"]
        or environment("cuda") != ticket["runtime"]
        or sha(Path("research/llm_rsi/phase2/blind.sh")) != ticket["runner"]
        or set(ticket["weights"]) != set(map(str, range(3101, 3117)))):
    raise RuntimeError("inference ticket mismatch")
PY
digest="$(sha256sum "$prompts" | cut -d' ' -f1)"
mkdir -p "$study"/{blind,blind-repeat,blind-logs}
replica="$(mktemp -d "$TMPDIR/replicate.XXXXXX")"
trap 'if [[ -d "$replica" ]]; then rm -r -- "$replica"; fi' EXIT
shift
for seed in "$@"; do
    [[ "$seed" =~ ^31(0[1-9]|1[0-6])$ ]]
    folder="$study/blind/$seed"
    proof="$study/blind-repeat/$seed.json"
    [[ ! -e "$folder" && ! -e "$proof" ]]
    [[ $(df -Pk "$study" | awk 'END {print $4}') -gt 16777216 ]]
    bound="$(python -B -c 'import sys,json; print(json.load(open(sys.argv[1]))["weights"][sys.argv[2]])' "$ticket" "$seed")"
    echo "inference $seed $(date -u +%FT%TZ)"
    for pass in primary repeat; do
        dest="$folder"
        if [[ "$pass" == repeat ]]; then dest="$replica/$seed"; fi
        python -B -u -m research.llm_rsi.phase2.deploy "$study/trained/$seed" "$dest" "$seed" \
            "$bound" "$prompts" "$digest" > "$study/blind-logs/$seed.$pass"
        tail -n 1 "$study/blind-logs/$seed.$pass"
    done
    cmp "$folder/manifest.json" "$replica/$seed/manifest.json"
    cp "$replica/$seed/manifest.json" "$proof"
    rm -r -- "$replica/$seed"
    echo "matched $seed $(date -u +%FT%TZ)"
done
