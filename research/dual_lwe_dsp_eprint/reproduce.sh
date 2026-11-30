#!/usr/bin/env bash
# One-command reproducibility harness for the IACR ePrint Artifact Bundle:
#   "Exact Finite-q Additive-Energy Moments, Markov-Stieltjes Waterfall Floors,
#    and FIPS 203 ML-KEM Decryption-Failure Tails"
#
# Zero external non-stdlib dependencies: requires only python3 (>=3.10) and g++ (C++17).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$ROOT/src"
DATA="$ROOT/data"
PAPER="$ROOT/paper"

echo "========================================================================"
echo "  1. Compiling C++17 exact verifiers (g++ -O3 -std=c++17)"
echo "========================================================================"
g++ -O3 -std=c++17 "$SRC/export_5abcd_moments.cpp" -o "$SRC/export_5abcd_moments"
g++ -O3 -std=c++17 "$SRC/item2_bkz_qary_bench.cpp" -o "$SRC/item2_bkz_qary_bench"
g++ -O3 -std=c++17 "$SRC/item3_mlkem_exact_dfr.cpp" -o "$SRC/item3_mlkem_exact_dfr"

echo ""
echo "========================================================================"
echo "  2. Item 1: Export 5A-5D Exact Moments & Run Markov-Stieltjes + Q[x] Sturm"
echo "========================================================================"
"$SRC/export_5abcd_moments" "$DATA/5abcd_moments.json"
python3 "$SRC/item1_markov_stieltjes_sos.py" "$DATA/5abcd_moments.json" | tee "$DATA/item1_output.txt"

echo ""
echo "========================================================================"
echo "  3. Item 2: Finite-q Rank-Stratification, Mazo-Odlyzko & BKZ (beta=8..20)"
echo "========================================================================"
python3 "$SRC/item2_mazo_odlyzko_check.py" | tee "$DATA/item2_mazo_output.txt"
"$SRC/item2_bkz_qary_bench" | tee "$DATA/item2_bkz_output.txt"

echo ""
echo "========================================================================"
echo "  4. Item 3: FIPS 203 ML-KEM Exact Rational Biases, Weak-Key & QROM DFR"
echo "========================================================================"
python3 "$SRC/item3_mlkem_exact_verify.py" | tee "$DATA/item3_rational_output.txt"
"$SRC/item3_mlkem_exact_dfr" | tee "$DATA/item3_dfr_output.txt"

echo ""
echo "========================================================================"
echo "  5. Items 4-6: Barrier, Localization, Unconditional DSP_beta & NP Floor"
echo "========================================================================"
python3 "$SRC/item4_waterfall_breakthrough.py" | tee "$DATA/item4_breakthrough_output.txt"
python3 "$SRC/item5_geometric_localization_verify.py" "$DATA/5abcd_moments.json" | tee "$DATA/item5_localization_output.txt"
python3 "$SRC/item6_unconditional_dsp_and_np_verify.py" "$DATA/5abcd_moments.json" | tee "$DATA/item6_unconditional_dsp_output.txt"

echo ""
echo "========================================================================"
echo "  6. LaTeX Manuscript Syntax / Citation / Label Verification & Build"
echo "========================================================================"
python3 "$SRC/check_latex_syntax.py" "$PAPER"
if command -v pdflatex >/dev/null 2>&1; then
  (cd "$PAPER" && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex)
  echo "Compiled $PAPER/main.pdf successfully."
else
  echo "pdflatex not installed in this environment; LaTeX syntax/ref/citation linter PASSED 100%."
fi

echo ""
echo "ALL REPRODUCIBILITY CHECKS & ZERO-FLOAT ASSERTIONS PASSED!"
