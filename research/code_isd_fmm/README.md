# `research/code_isd_fmm` — FMM + Nearest-Neighbor Search in Code-Based ISD, Subset-Sum, and Binary/Ternary LWE & NTRU

Reproducible theoretical & asymptotic cryptanalysis suite investigating Hybrid Outer-LSF (May–Ozerov 2015 / BDGL 2016) + Inner Valiant / Karppa–Kaski–Kohonen (KKK 2016/2018) / Alman (SOSA 2019) Tensor-Block Fast Matrix Multiplication.

## Modules

- `entropy.py`: Binary/multinomial Shannon entropy, inverse binary entropy, Gilbert–Varshamov distance, exact normalized Krawtchouk recurrence, and saddle-point Krawtchouk asymptotics.
- `nns_models.py`: Exact 6-component cost accounting for Spherical (BDGL) and Uniform/Sparse Binary Hamming (May–Ozerov) NNS with both square-only block tiling ($\omega \in \{2.371339, 2.25, 2.0\}$) and proven rectangular MM ($\alpha_{\text{rect}} = 0.321334$), across `exact_krawtchouk`, `simhash_exact`, and `ideal_large_d` sketch models.
- `isd_baselines.py`: Exact asymptotic optimizers reproducing published ISD baselines (Prange, Stern, Dumer, MMT, BJMM-2/3, May–Ozerov 2015, Both–May WCC 2017 / Esser–Bellini 2022, and Carrier–Esser corrected all-NNS Both–May) with exact `2 * loss2` probability conservation.
- `isd_fmm.py`: Direct query audit and warm-started joint re-optimization of Code-Based ISD with Hybrid Hamming LSF + FMM across half-distance, full-distance, low-rate GV, high-error LPN, PQC-like low-weight, and memory-constrained regimes.
- `lwe_subset_sum.py`: Exact representation-tree optimizers reproducing Horowitz–Sahni, HGJ, BCJ-3/4, May (CRYPTO 2021) Binary/Ternary LWE & NTRU, and Esser (ePrint 2026/2997)-style filtered LSF trees, plus Hybrid LSF + FMM integration.
- `toy_empirical.py`: Strictly synthetic toy-dimension random-vector experiments verifying two-stage Kronecker sketch orthogonality ($\operatorname{Var}/(G^2 D) \approx 1$), Krawtchouk signal amplitude, $p$-biased bucket moment blowup + fast Hadamard-diagonal orthogonal rotation stabilization, and finite-$d$ Hamming LSF probability conservation.
- `run_experiments.py`: Master 5-pillar experiment driver writing `results/code_isd_fmm_results.json`.
- `generate_tables.py` & `plot_phase_diagrams.py`: Automated Markdown table and PNG figure generators from `results/code_isd_fmm_results.json`.

## Quick Reproduction

```bash
# Run all unit & mathematical invariant tests
uv run --extra dev pytest tests/test_code_isd_fmm.py -v

# Reproduce full 5-pillar experimental JSON results
PYTHONUNBUFFERED=1 uv run python -m research.code_isd_fmm.run_experiments

# Generate exact Markdown tables and figures
uv run python -m research.code_isd_fmm.generate_tables
uv run --extra dev python -m research.code_isd_fmm.plot_phase_diagrams
```

Full mathematical proofs, audit results, and tables are in [`reports/code_isd_lwe_fmm_nns.md`](../../reports/code_isd_lwe_fmm_nns.md).
