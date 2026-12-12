#!/usr/bin/env bash
# Inference only. Both processes read exactly the same locked source and FP32 model files.
set -euo pipefail
umask 077
: "${RSI_ROOT:?named evidence directory}" "${TMPDIR:?private scratch}"
[[ "$(hostname -s)" == bazzite && "$(stat -c %a "$TMPDIR")" == 700 && "$PWD" == "$TMPDIR" ]] || exit 1
export PYTHONPATH="$PWD"
[[ "$RSI_ROOT" == "$HOME/Documents/projects/ai/research/llm_rsi/artifacts/phase2" ]] || exit 1
study="$RSI_ROOT/trial1"
issued="$study/issued"
ticket="$issued/ticket.json"
prompts="$issued/prompts.npz"
[[ "$(sha256sum "$ticket" | cut -d' ' -f1)" == "$1" ]] || exit 1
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
shift
[[ $# -gt 0 ]] || exit 1
[[ $(df -Pk "$study" | awk 'END {print $4}') -gt $((16777216+2097152*$#)) ]] || exit 1
[[ $(df -Pk "$TMPDIR" | awk 'END {print $4}') -gt 4194304 ]] || exit 1
replica="$(mktemp -d "$TMPDIR/replicate.XXXXXX")"
function close_inference() {
    status=$?
    if [[ -d "$replica" ]]; then
        if [[ $status != 0 && -n "${seed:-}" ]]; then
            (
                cd "$replica"
                printf 'exit %s\n' "$status"
                find . -type f -exec sha256sum {} +
            ) > "$study/blind-logs/failed-$seed-$(basename "$replica").txt" || true
        fi
        rm -r -- "$replica"
    fi
}
trap close_inference EXIT
for seed in "$@"; do
    [[ "$seed" =~ ^31(0[1-9]|1[0-6])$ ]] || exit 1
    folder="$study/blind/$seed"
    proof="$study/blind-repeat/$seed.json"
    [[ ! -e "$folder" && ! -e "$proof" ]] || exit 1
    [[ $(df -Pk "$study" | awk 'END {print $4}') -gt 16777216 ]] || exit 1
    bound="$(python -B -c 'import sys,json; print(json.load(open(sys.argv[1]))["weights"][sys.argv[2]])' "$ticket" "$seed")"
    echo "inference $seed $(date -u +%FT%TZ)"
    for pass in primary repeat; do
        dest="$folder"
        if [[ "$pass" == repeat ]]; then dest="$replica/$seed"; fi
        echo "begin $pass $seed $(date -u +%FT%TZ)"
        log="$study/blind-logs/$seed.$pass"
        python -B -u -m research.llm_rsi.phase2.deploy "$study/trained/$seed" "$dest" "$seed" \
            "$bound" "$prompts" "$digest" > "$log" 2> "$log.err"
        [[ "$(grep -c '^inference ' "$log")" == 1 ]] || exit 1
        receipt="$(grep '^inference ' "$log")"
        proof_sha="$(sha256sum "$dest/manifest.json" | cut -d' ' -f1)"
        [[ "$receipt" =~ ^inference\ $seed\ $proof_sha\ [1-9][0-9]*$ ]] || exit 1
        if [[ "$pass" == repeat ]]; then cp "$dest/manifest.json" "$proof"; fi
        echo "receipt $pass $receipt"
    done
    cmp "$folder/manifest.json" "$replica/$seed/manifest.json"
    rm -r -- "$replica/$seed"
    echo "matched $seed $(date -u +%FT%TZ)"
done
