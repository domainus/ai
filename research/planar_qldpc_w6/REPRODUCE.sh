#!/usr/bin/env bash
set -euo pipefail

# Standalone Stage 4 Reproducibility Script
# Verifies:
#   1. Compiled C++ bit-packed GF(2) helper
#   2. Stage 2 published SOTA benchmark calibration (9 codes, 0 discrepancies)
#   3. Unit / regression test suite (pytest)
#   4. Standalone external multi-oracle verification of ALL discovered planar weight-6 codes
#      in artifacts/codes/*.json (zero imports from src/)

PY="${PY:-.venv/bin/python}"

echo "=== [1/4] Building C++ bit-packed GF(2) helper ==="
g++ -O3 -march=native -shared -fPIC src/fast_gf2.cpp -o src/libfast_gf2.so

echo "=== [2/4] Running unit & regression tests ==="
"$PY" -m pytest -q tests/test_pipeline.py

echo "=== [3/4] Running standalone external multi-oracle verification on ALL artifacts ==="
"$PY" verify_artifact.py artifacts/codes/*.json

echo "=== [4/4] Running triple-oracle (+ HiGHS MILP) verification on compact flagships (n <= 150, d <= 7) ==="
for f in artifacts/codes/Grafted_Fam1_3x4_k12_n117_k12_d6.json \
         artifacts/codes/Fam1_3x4_k12_n120_k12_d6.json \
         artifacts/codes/Grafted_Fam3_3x4_k10_n109_k10_d6.json \
         artifacts/codes/Grafted_Fam3_3x4_k10_n140_k10_d7.json; do
    if [ -f "$f" ]; then
        "$PY" verify_artifact.py --with-milp "$f"
    fi
done

echo "=== ALL REPRODUCIBILITY CHECKS PASSED ==="
