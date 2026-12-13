#!/usr/bin/env bash
# Run from a private source archive. Preserve both receipts and the primary traces.
set -euo pipefail
umask 077
test "$(hostname -s)" = bazzite
test "$(id -un)" = ryan
test "$(stat -c %a "$HOME/tmp")" = 700
test "$TMPDIR" = "$PWD"
test "$(stat -c %a "$TMPDIR")" = 700
base="$HOME/Documents/projects/ai"
root="$base/research/llm_rsi/artifacts/phase2/crossover"
python="$base/.venv/bin/python"
mkdir "$root"
mkdir "$root"/{primary,receipts}
exec > "$root/run.log" 2>&1
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module=research.llm_rsi.phase2.crossover.fit
for s in {3101..3116}; do
    echo "start $s $(date -u +%FT%TZ)"
    "$python" -B -m "$module" "$s" "$root/primary/$s" > "$root/receipts/$s.primary"
    echo "primary $s $(date -u +%FT%TZ)"
    "$python" -B -m "$module" "$s" "$TMPDIR/repeat-$s" > "$root/receipts/$s.repeat"
    cmp "$root/primary/$s/manifest.json" "$TMPDIR/repeat-$s/manifest.json"
    cut -d' ' -f1-3 "$root/receipts/$s.primary" > "$TMPDIR/$s.first"
    cut -d' ' -f1-3 "$root/receipts/$s.repeat" | cmp - "$TMPDIR/$s.first"
    rm -r -- "$TMPDIR/repeat-$s"
    echo "matched $s $(date -u +%FT%TZ)"
done
echo "complete $(date -u +%FT%TZ)"
