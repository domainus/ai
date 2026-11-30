# Formal arXiv-Style Preprints & Consolidated T3 Code Findings

This directory contains the formal arXiv-formatted LaTeX preprint consolidating all verified research programs executed across parallel T3 Code threads in `domainus/ai` through **November 30, 2026**, along with its companion BibTeX database and provenance map.

## Files

| File | Description |
|---|---|
| [`t3_code_consolidated_findings_arxiv.pdf`](t3_code_consolidated_findings_arxiv.pdf) | Compiled arXiv-formatted PDF of the consolidated technical monograph (built via `tectonic 0.17.0`). |
| [`t3_code_consolidated_findings_arxiv.tex`](t3_code_consolidated_findings_arxiv.tex) | Self-contained arXiv-formatted LaTeX preprint (`11pt`, `a4paper`, `article`, inline `thebibliography`, `\resizebox`-guarded tables) covering all six verified T3 Code research programs, raw-artifact tables, falsified hypotheses, caveats, and cryptographic provenance. |
| [`t3_code_consolidated_findings_arxiv.bib`](t3_code_consolidated_findings_arxiv.bib) | Companion BibTeX bibliography of all primary references, standards, and IACR ePrints cited in the monograph. |
| [`dual_lwe_dsp_eprint.pdf`](dual_lwe_dsp_eprint.pdf) | Compiled LLNCS IACR ePrint PDF on finite-$q$ additive-energy moments, unconditional $\mathrm{DSP}_\beta$ geometric localization, and exact FIPS 203/204 failure & platykurtic tails (mirror of [`../research/dual_lwe_dsp_eprint/paper/main.pdf`](../research/dual_lwe_dsp_eprint/paper/main.pdf)). |
| [`../research/dual_lwe_dsp_eprint/paper/main.tex`](../research/dual_lwe_dsp_eprint/paper/main.tex) | LaTeX source for the standalone LLNCS IACR ePrint manuscript. |

## Building the PDF (TeX Live / Overleaf / arXiv)

```bash
cd papers
pdflatex -interaction=nonstopmode t3_code_consolidated_findings_arxiv.tex
pdflatex -interaction=nonstopmode t3_code_consolidated_findings_arxiv.tex
```

*(Note: `t3_code_consolidated_findings_arxiv.tex` embeds `thebibliography` directly so it compiles cleanly on arXiv and Overleaf without requiring a separate BibTeX pass, while `t3_code_consolidated_findings_arxiv.bib` is provided for citation reuse.)*

## Consolidated Research Programs & Repository Locations

1. **Verifiable Polar Orthogonalization, Exact `sm_120` MMA Arithmetic & Blackwell NVFP4 W4A4 Inference (Cycles 1–6):** `main` (`81ae062`) + active `C6-04 v3` on `origin/exp/c6-04-remediate-v3` (`ceb532a`).
2. **GPU-Accelerated GNFS v12 (416-bit Frontier) & RSA-2048 Feasibility Audit:** `research/polynomial-prime-factoring` (`81b4e094`, 14 commits, 168/168 tests) + [`reports/rsa-2048-factoring-feasibility.md`](../reports/rsa-2048-factoring-feasibility.md).
3. **Autonomous Frontier Cryptanalysis of Standards (Waves 1–8 + 11 Sibling Tracks):** `research/cryptoanalysis-advance` (`502e3d5`, 245 tests) + `research/pqc-physical-sifa-qruov` (`4f844738`), `research/pq-protocols-spqr-mls-composite` (`b6983460`), `research/symmetric-accordions-rijndael256-q2` (`b8e87ec9`), and individual sibling track branches.
4. **Unconditional $\mathrm{DSP}_\beta$ Dual-Sieve Floors & Exact FIPS 203/204 Tails:** [`research/dual_lwe_dsp_eprint/`](../research/dual_lwe_dsp_eprint/).
5. **Exhaustive Exact-SAT Discovery of Weight-6 Planar Open-Boundary qLDPC Codes:** [`research/planar_qldpc_w6/`](../research/planar_qldpc_w6/) (33,475-tile census, tri-oracle CryptoMiniSat/CaDiCaL/HiGHS verification, 3/3 pipeline tests).
6. **Companion Baselines (SHA-256 Witnesses & Local $B=1$ LLM Roofline):** [`research/sha256_cryptanalysis/`](../research/sha256_cryptanalysis/) (`tests/test_sha256_witness.py`, 5/5 tests) + [`reports/local_llm_speed_sota.md`](../reports/local_llm_speed_sota.md).
