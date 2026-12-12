#!/usr/bin/env bash
# Run from the staged, source-only directory. Outputs and private scratch are separate.
set -euo pipefail
umask 077
: "${RSI_ROOT:?named evidence directory}" "${TMPDIR:?private scratch}"
[[ "$(hostname -s)" == bazzite && "$(stat -c %a "$TMPDIR")" == 700 ]]
[[ "$PWD" == "$TMPDIR" && "$RSI_ROOT" == "$HOME/Documents/projects/ai/research/llm_rsi/artifacts/phase2" ]]
export PYTHONPATH="$PWD"
python -B - <<'PY'
from research.llm_rsi.phase2.runtime import configure, environment
configure("cuda")
stack = environment("cuda")
wanted = dict(python="3.13.12", torch="2.14.1+cu130", cuda="13.0", cudnn=92400,
              numpy="2.5.5", gpu="NVIDIA GeForce RTX 5080")
if any(stack[k] != v for k, v in wanted.items()):
    raise RuntimeError("preflight stack mismatch")
print("runtime", stack, flush=True)
PY

root="$RSI_ROOT/trial1"
mkdir -p "$root"/{trained,repeats,logs}
replica="$(mktemp -d "$TMPDIR/repeat.XXXXXX")"
trap 'if [[ -d "$replica" ]]; then rm -r -- "$replica"; fi' EXIT

for seed in "$@"; do
    [[ "$seed" =~ ^31(0[1-9]|1[0-6])$ ]]
    primary="$root/trained/$seed"
    proof="$root/repeats/$seed.json"
    [[ ! -e "$primary" && ! -e "$proof" ]]
    [[ $(df -Pk "$root" | awk 'END {print $4}') -gt 41943040 ]]
    echo "training $seed $(date -u +%FT%TZ)"
    python -B -u -m research.llm_rsi.phase2.produce "$primary" "$seed" > "$root/logs/$seed.fit"
    tail -n 1 "$root/logs/$seed.fit"
    echo "clean process $seed $(date -u +%FT%TZ)"
    python -B -u -m research.llm_rsi.phase2.produce "$replica/$seed" "$seed" > "$root/logs/$seed.repeat"
    tail -n 1 "$root/logs/$seed.repeat"
    cmp "$primary/manifest.json" "$replica/$seed/manifest.json"
    cp "$replica/$seed/manifest.json" "$proof"
    rm -r -- "$replica/$seed"
    echo "matched $seed $(date -u +%FT%TZ)"
done
