#!/usr/bin/env bash
# Separate deployment namespace and random stream. One public large card per input.
set -euo pipefail
umask 077
: "${RSI_ROOT:?named evidence directory}" "${TMPDIR:?private scratch}"
[[ "$(hostname -s)" == bazzite && "$(stat -c %a "$TMPDIR")" == 700 && "$PWD" == "$TMPDIR" ]] || exit 1
[[ "$RSI_ROOT" == "$HOME/Documents/projects/ai/research/llm_rsi/artifacts/phase2" ]] || exit 1
export PYTHONPATH="$PWD"
study="$RSI_ROOT/trial1/development"
source="$RSI_ROOT/trial1/trained/3101"
[[ ! -e "$study/blind" && ! -e "$study/blind-repeat" ]] || exit 1
mkdir "$study"/{blind,blind-repeat,blind-logs}
replica="$(mktemp -d "$TMPDIR/public.XXXXXX")"
trap 'if [[ -d "$replica" ]]; then rm -r -- "$replica"; fi' EXIT
for pass in primary repeat; do
    dest="$study/blind/2902"
    if [[ "$pass" == repeat ]]; then dest="$replica/2902"; fi
    log="$study/blind-logs/2902.$pass"
    python -B -u -m research.llm_rsi.phase2.deploy "$source" "$dest" 2902 \
        "$2" "$study/prompts.npz" "$1" > "$log" 2> "$log.err"
    [[ "$(grep -c '^inference ' "$log")" == 1 ]] || exit 1
    receipt="$(grep '^inference ' "$log")"
    proof_sha="$(sha256sum "$dest/manifest.json" | cut -d' ' -f1)"
    [[ "$receipt" =~ ^inference\ 2902\ $proof_sha\ [1-9][0-9]*$ ]] || exit 1
    echo "receipt $pass $receipt"
done
cmp "$study/blind/2902/manifest.json" "$replica/2902/manifest.json"
cp "$replica/2902/manifest.json" "$study/blind-repeat/2902.json"
