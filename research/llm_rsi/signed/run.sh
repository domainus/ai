#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
mkdir -p -m 0700 "$HOME/tmp"
[[ "$(stat -f '%Lp' "$HOME/tmp")" == 700 ]] || { echo "Use private ~/tmp" >&2; exit 1; }
task_tmp="$(mktemp -d "$HOME/tmp/pi-llm-rsi-c12.XXXXXX")"
trap 'if [[ -d "$task_tmp" ]]; then rm -r -- "$task_tmp"; fi' EXIT
export TMPDIR="$task_tmp" TMP="$task_tmp" TEMP="$task_tmp"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin="${PYTHON:-python3}"
case "${1:-}" in
    test) "$python_bin" -B -m pytest -q -p no:cacheprovider tests/test_rsi_signed*.py ;;
    proof) "$python_bin" -B -m research.llm_rsi.signed.bound ;;
    forecast) "$python_bin" -B -m research.llm_rsi.signed.walk ;;
    simulate) "$python_bin" -B -m research.llm_rsi.signed.reproduce ;;
    train) "$python_bin" -B -m research.llm_rsi.signed.prepare ;;
    freeze|score|verify|replay) "$python_bin" -B -m research.llm_rsi.signed.experiment "$1" ;;
    *) echo "Use test, proof, forecast, simulate, train, freeze, score, verify or replay" >&2; exit 2 ;;
esac
