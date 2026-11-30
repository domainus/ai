# Formal arXiv-Style Preprints & Consolidated T3 Code Findings

This directory contains the formal arXiv-formatted LaTeX preprint consolidating all verified research programs executed across parallel T3 Code threads in `domainus/ai` through **November 30, 2026**, along with its companion BibTeX database and provenance map.

## Files

| File | Description |
|---|---|
| [`t3_code_consolidated_findings_arxiv.pdf`](t3_code_consolidated_findings_arxiv.pdf) | Compiled arXiv-formatted PDF of the consolidated technical monograph covering all six T3 Code research programs (14 pages, `tectonic 0.17.0`). |
| [`t3_code_consolidated_findings_arxiv.tex`](t3_code_consolidated_findings_arxiv.tex) | LaTeX source for the consolidated monograph (`11pt`, `a4paper`, inline `thebibliography`). |
| [`t3_code_consolidated_findings_arxiv.bib`](t3_code_consolidated_findings_arxiv.bib) | Companion BibTeX bibliography for the consolidated monograph. |
| [`planar_weight6_qldpc_arxiv.pdf`](planar_weight6_qldpc_arxiv.pdf) | **Standalone arXiv / *PRX Quantum*-style PDF** on the exhaustive 33,475-tile weight-6 planar open-boundary qLDPC census, `Fam1_3x4_k12`, tri-oracle SAT/MILP verification, **orthogonal-sweep hook-safe SAT interleaving (depth 7--8, 8/8 full $d_{\mathrm{circ}}$)**, and full $R=d$ `Stim` + `BP-LSD-0` threshold benchmarks (7 pages; source: [`planar_weight6_qldpc_arxiv.tex`](planar_weight6_qldpc_arxiv.tex), figure: [`figures/planar_qldpc_stim_threshold.pdf`](figures/planar_qldpc_stim_threshold.pdf)). |
| [`certified_j1j2_sdp_bounds_arxiv.pdf`](certified_j1j2_sdp_bounds_arxiv.pdf) | **Standalone arXiv PDF** on computer-verifiable thermodynamic-limit ($N\to\infty$) lower bounds for the 2D $J_1\text{--}J_2$ Heisenberg antiferromagnet via $\mathrm{SU}(2)\times D_4$ Schur--Weyl operator-telescoping SDPs (`2x2`, `5-star`, `3x3` via 50-digit `mpmath.iv` Cholesky from 12 duals, and `12-site D4 octagon` via 100% bit-exact integer SOS+Gershgorin on raw $S_z$ sectors up to $924\times 924$; 6 pages; source: [`certified_j1j2_sdp_bounds_arxiv.tex`](certified_j1j2_sdp_bounds_arxiv.tex), figure: [`figures/j1j2_certified_sdp_bounds.pdf`](figures/j1j2_certified_sdp_bounds.pdf)). |
| [`sm120_tensor_core_arithmetic_arxiv.pdf`](sm120_tensor_core_arithmetic_arxiv.pdf) | **Standalone arXiv PDF** establishing the bit-exact microarchitectural specification of NVIDIA Blackwell (`sm_120`, RTX 5080) Tensor-Core MMA arithmetic across FP16/BF16 (`m16n8k16`, 26-bit), FP8 `e4m3`/`e5m2` (`m16n8k32`, 26-bit — proving no Hopper FP22 truncation), and block-scaled MXFP4/NVFP4 (`m16n8k64`, unified $4\times 16$ exact inner sub-blocks + 36-bit outer adder, `0 / 140,000` live FP8/FP4 mismatches and `0 / 263,934` combined with C5-01; source: [`sm120_tensor_core_arithmetic_arxiv.tex`](sm120_tensor_core_arithmetic_arxiv.tex), figure: [`figures/sm120_mma_architecture.pdf`](figures/sm120_mma_architecture.pdf)). |
| [`blackwell_polar_nvfp4_arxiv.pdf`](blackwell_polar_nvfp4_arxiv.pdf) | **Standalone arXiv PDF** for Cycles 1–6 AI systems: `PolarSwitch`/`SchattenSwitch` (RTX 5080 & M5 Max), bit-exact `sm_120` MMA arithmetic + chunked SYRK, Muon iso-loss PTQ, and `C6-02`/`C6-03`/`C6-04 v3` NVFP4 & selective FP8-hybrid Pareto frontiers (8 pages; source: [`blackwell_polar_nvfp4_arxiv.tex`](blackwell_polar_nvfp4_arxiv.tex), figure: [`figures/blackwell_nvfp4_pareto_and_speedup.pdf`](figures/blackwell_nvfp4_pareto_and_speedup.pdf)). |
| [`dual_lwe_dsp_eprint.pdf`](dual_lwe_dsp_eprint.pdf) | Compiled LLNCS IACR ePrint PDF on finite-$q$ additive-energy moments, unconditional $\mathrm{DSP}_\beta$ geometric localization, and exact FIPS 203/204 failure & platykurtic tails (10 pages; mirror of [`../research/dual_lwe_dsp_eprint/paper/main.pdf`](../research/dual_lwe_dsp_eprint/paper/main.pdf)). |
| [`../research/dual_lwe_dsp_eprint/paper/main.tex`](../research/dual_lwe_dsp_eprint/paper/main.tex) | LaTeX source for the standalone LLNCS IACR ePrint manuscript. |

## Building the PDF (TeX Live / Overleaf / arXiv)

```bash
cd papers
pdflatex -interaction=nonstopmode t3_code_consolidated_findings_arxiv.tex
pdflatex -interaction=nonstopmode t3_code_consolidated_findings_arxiv.tex
```

*(Note: `t3_code_consolidated_findings_arxiv.tex` embeds `thebibliography` directly so it compiles cleanly on arXiv and Overleaf without requiring a separate BibTeX pass, while `t3_code_consolidated_findings_arxiv.bib` is provided for citation reuse.)*

## Consolidated Research Programs & Repository Locations

1. **Verifiable Polar Orthogonalization, Exact `sm_120` MMA Arithmetic & Blackwell NVFP4/FP8 Inference (Cycles 1–6):** `main` (`81ae062`) + canonical `C6-04 v3` (`8dfb276`) + unified FP8/MXFP4/NVFP4 MMA spec in [`research/blackwell_mma_spec/`](../research/blackwell_mma_spec/) (`tests/test_sm120_fp8_fp4_mma.py`, 7/7 tests, `0 / 140,000` live RTX 5080 bitwise mismatches).
2. **GPU-Accelerated GNFS v12 (416-bit Frontier) & RSA-2048 Feasibility Audit:** `research/polynomial-prime-factoring` (`81b4e094`, 14 commits, 168/168 tests) + [`reports/rsa-2048-factoring-feasibility.md`](../reports/rsa-2048-factoring-feasibility.md).
3. **Autonomous Frontier Cryptanalysis of Standards (Waves 1–8 + 11 Sibling Tracks):** `research/cryptoanalysis-advance` (`502e3d5`, 245 tests) + `research/pqc-physical-sifa-qruov` (`4f844738`), `research/pq-protocols-spqr-mls-composite` (`b6983460`), `research/symmetric-accordions-rijndael256-q2` (`b8e87ec9`), and individual sibling track branches.
4. **Unconditional $\mathrm{DSP}_\beta$ Dual-Sieve Floors & Exact FIPS 203/204 Tails:** [`research/dual_lwe_dsp_eprint/`](../research/dual_lwe_dsp_eprint/).
5. **Exhaustive Exact-SAT Discovery & Hook-Safe Interleaving of Weight-6 Planar Open-Boundary qLDPC Codes:** [`research/planar_qldpc_w6/`](../research/planar_qldpc_w6/) (33,475-tile census, tri-oracle verification, orthogonal-sweep hook-safe SAT depth 7--8, full $R=d$ Stim + `BP-LSD-0` sweeps, 4/4 pipeline tests).
6. **Certified Thermodynamic-Limit Lower Bounds for the 2D $J_1\text{--}J_2$ Heisenberg Model:** [`research/j1j2_sdp_cert/`](../research/j1j2_sdp_cert/) ($\mathrm{SU}(2)\times D_4$ Schur--Weyl SDP + zero-trust 50-digit interval Cholesky & bit-exact integer SOS verifier across 36/36 $(J_2/J_1, \text{cluster})$ pairs, `tests/test_j1j2_sdp_cert.py`, 3/3 tests).
7. **Companion Baselines (SHA-256 Witnesses & Local $B=1$ LLM Roofline):** [`research/sha256_cryptanalysis/`](../research/sha256_cryptanalysis/) (`tests/test_sha256_witness.py`, 5/5 tests) + [`reports/local_llm_speed_sota.md`](../reports/local_llm_speed_sota.md).
