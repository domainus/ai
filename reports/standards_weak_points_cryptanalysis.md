# Weak Points of Standardized Lattice & FHE Cryptosystems: De-Clumped Dual-Hash Ring-Asymmetric MITM, NIST PQC RAM-Constrained Erosion, and ML-DSA Margin Analysis

**Date:** November 29, 2026  
**Scope:** Defensive, purely theoretical & concrete-margin cryptanalysis of deployed cryptographic standards (**NIST FIPS 203 ML-KEM**, **FIPS 204 ML-DSA**, **FIPS 206 FN-DSA**, and **HomomorphicEncryption.org / OpenFHE / SEAL / Lattigo / HElib** sparse-secret Ring-LWE FHE standards), paired with live small-dimension synthetic verification ($N \le 48$ for end-to-end Ring-LWE secret recovery). **No live deployment or production key is targeted.**

---

## Executive Summary

We identify and quantify **three structural weak-point regimes** across existing post-quantum and homomorphic encryption standards:

1. **Standardized Sparse-Secret Ring-LWE FHE (CKKS / BGV / BFV — HomomorphicEncryption.org, OpenFHE, SEAL, Lattigo, HElib) — NEW SOTA ATTACK (Theorems 6 & 7):**
   - **Theorem 6 (De-Clumped Cyclic Autocorrelation):** Contiguous column-drop windows $I = [0, k)$ in ring hybrid decoding suffer an $(N/h)$-fold cyclic clumping collapse (at most $h$-fold hit boost instead of $N$-fold; exact Stevens inclusion–exclusion for $w=0$). Replacing $[0, k)$ with a fixed low-autocorrelation non-contiguous subset $I \subset \mathbb{Z}/N\mathbb{Z}$ ($A_I(\delta) = |I \cap (I+\delta)| \approx k^2/N$) cancels pairwise shift correlation identically via $1 - \frac{2k - k^2/N}{N} \equiv (1 - k/N)^2$, restoring the full $N$-fold hit probability $P_{\text{cyc}} = 1 - (1 - p_{\text{pair}})^N$ (**`16.5×` to `46.1×`** measured boost at $N=4096, h=64$).
   - **Theorem 7 (Correlation-Free Dual-Hash Ring-Asymmetric MITM):** Using $r_{\text{hash}} < \beta$ linearly independent short dual vectors $(y_\ell, x_\ell)$ from a **single** BKZ-$\beta$ reduction on $A_{[N]\setminus I}$ with random-shift $b$-bit quantization eliminates Babai back-substitution boundary-crossing blowup ($1/(2\ln\delta)$), proves collision match probability $p_{\text{match}} \ge 1/2$ via the **correlation-free union bound** ($\sum_\ell \sqrt{8/\pi}\,2^b\sigma_{\text{dual},\ell}/q \le 1/2$, zero independence assumption!), builds the shift-independent left table $L_1$ **once**, and optimizes the asymmetric MITM balance $S_1 = N \cdot S_2 = \sqrt{N \cdot S_{\text{split}}(k, w)}$ across all $N$ cyclic shifts.
   - **Concrete Impact:** Shaves **`-5.4` to `-11.2` full bits BELOW Hou–Jiang (CRYPTO 2026)** (`-4.4` to `-8.1` bits of pure Asymmetric-MITM gain even if Hou–Jiang is upgraded with our own $O(w)$ dual-vector verifier instead of $O(d^2)$ Babai NP!) and **`-11.2` to `-11.8` bits BELOW Standard Dual-MITM** across all 7 evaluated standardized FHE parameter sets — dropping the conservative 128-bit `HEStd-128` parameter set ($N = 2^{15}, \log_2 Q = 779, h = 192$) from `129.6b` (Primal uSVP) / `114.0b` (Hou–Jiang CRYPTO 2026) / `113.5b` (Dual-upgraded HJ'26) down to **`107.6 bits`**, and classic CKKS bootstrapping ($N = 2^{15}, \log_2 Q = 881, h = 64$) from `111.4b` down to **`70.4 bits`**. Even under a strict **$2^{64}$-bit RAM cap**, our attack still beats Hou–Jiang on 6 of 7 parameter sets (by `-1.7b` to `-11.2b`). (Combining with 2-level BJMM/May Rep-0 representation splitting offers an estimated ~3–5 bits of further headroom.)
   - **Live End-to-End Verification:** Implemented and executed end-to-end secret recovery on real sparse ternary Ring-LWE instances (`Toy-RLWE-N32-h5` and `Toy-RLWE-N48-h6`) using exact integer LLL on $\Lambda_q^*(A_{[N]\setminus I})$, achieving **`20/20` (100%) exact secret recovery across 10 independent random seeds** (0.70s / 1.10s per instance, zero false positives on the default seed), alongside FFT Monte Carlo verification of joint $(I_1, I_2)$ de-clumping (`22.5×`–`61.0×` boost over contiguous windows, matching $1 - (1 - p_{\text{pair}})^N$ to `< 1.8%`).

2. **NIST FIPS 203 (ML-KEM), FIPS 204 (ML-DSA), & FIPS 206 (FN-DSA) — Concrete RAM-Constrained Margin Erosion:**
   - Under realistic hardware RAM caps ($2^{80}$–$2^{160}$ bits) where standard BDGL 2-sieving ($0.2075\beta$) cannot fit in memory, plugging our proved **1D Bipartite Antipodal 4-Merge ($\gamma_a = +1$)** and **`4-seq(1+1+2)`** frontier into the exact GSA + Ducas d4f estimator erodes **`-5.8` to `-16.0` full bits** relative to published [CL23]/[HKL18] RAM-constrained security:
     - `ML-KEM-512` ($2^{80}$ RAM): `123.43b` $\to$ **`117.64b`** (`-5.79b`)
     - `FN-DSA-512 Forgery` ($2^{80}$ RAM): `132.27b` $\to$ **`124.44b`** (`-7.83b`)
     - `ML-DSA-44` ($2^{80}$ RAM): `141.17b` $\to$ **`130.99b`** (`-10.18b`)
     - `ML-KEM-768` & `ML-DSA-65` ($2^{112}$ RAM): `216.21b` $\to$ **`203.73b`** (**`-12.48b`, crossing below NIST Level 3 `207b`**)
     - `ML-DSA-87` ($2^{160}$ RAM): `270.55b` $\to$ **`256.75b`** (`-13.80b`)
     - `ML-KEM-1024` ($2^{160}$ RAM): `280.28b` $\to$ **`264.25b`** (**`-16.03b`, crossing below NIST Level 5 `272b`**)

3. **NIST FIPS 204 (ML-DSA) Structural Margin Audit ($\ell_\infty$-MSIS vs Nonce Leakage Cliff):**
   - **Honest Negative/Defensive Finding on $\ell_\infty$-MSIS:** Filtering the entire $2^{0.2075\beta}$ BKZ-$\beta$ sieve pool shaves `-11.1 bits` (`162.0b -> 150.9b`) on `ML-DSA-44 SelfTargetMSIS` and `-9.1 bits` (`142.4b -> 133.4b`) on `MSIS-2x` relative to single-vector Gaussian tail estimation, **but** FIPS 204's official uniform-box $\ell_2$ lower bound (`141.3b` / `124.9b`) remains strictly conservative across all parameter sets.
   - **Sharp Practical Weak Point — Non-Modular Signing Equation ($z = y + c s_1$ over $\mathbb{Z}$):** Because ML-DSA's signing equation has no $\bmod q$ wrap-around, leaking $b_{\text{leak}}$ bits per masking nonce coefficient $y_i$ (e.g., via rejection-sampling side-channels) shrinks polynomial-time linear-regression key-recovery signatures by $4^{b_{\text{leak}}}$: at $b_{\text{leak}} = 10$ bits/coeff, `ML-DSA-44` collapses from `124.0b` to **0 bits** in `3,431` signatures; at $b_{\text{leak}} = 12$ bits/coeff, `ML-DSA-44` falls in **`215` signatures** and `ML-DSA-87` (`252.4b`) falls in **`2,231` signatures**.

---

## 1. Standardized FHE (CKKS / BGV / BFV) Benchmark Table

Verified in [`fhe_ring_hybrid_attack.py`](file:///home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/standards_cryptanalysis/fhe_ring_hybrid_attack.py) and [`results/fhe_ring_hybrid_attack.json`](file:///home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/results/fhe_ring_hybrid_attack.json) using a single RLWE sample ($m \le N$), consistent Core-SVP + $8d$ BKZ tour cost, strict linear-independence guard ($r_{\text{hash}} < \beta$), and the correlation-free union bound:

| Parameter Set | $N$ | $\log_2 Q$ | $h$ | Primal uSVP | Std Dual-MITM | Hou–Jiang '26 | **Our Dual-Hash Ring-Asym-MITM** | **Gain vs HJ'26** | **Gain vs uSVP** | $\beta$ / $r_{\text{hash}}$ / $\log_2|L_1|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `HEStd-128-15-h192` | $2^{15}$ | 779 | 192 | 129.6b | 119.2b | 114.0b | **`107.6b`** | **`-6.4b`** | **`-22.0b`** | $\beta=291, r=95, 2^{92.1}$ |
| `CKKS-Boot-16-h192` | $2^{16}$ | 1770 | 192 | 111.8b | 106.0b | 100.3b | **`94.5b`** | **`-5.8b`** | **`-17.3b`** | $\beta=252, r=85, 2^{82.8}$ |
| `CKKS-Boot-15-h192` | $2^{15}$ | 881 | 192 | 111.4b | 105.8b | 99.9b | **`94.5b`** | **`-5.4b`** | **`-16.9b`** | $\beta=249, r=84, 2^{81.4}$ |
| `CKKS-Boot-15-h128` | $2^{15}$ | 881 | 128 | 111.4b | 98.3b | 94.9b | **`87.1b`** | **`-7.7b`** | **`-24.3b`** | $\beta=222, r=72, 2^{69.7}$ |
| `CKKS/OpenFHE-14-h128` | $2^{14}$ | 438 | 128 | 111.0b | 98.6b | 94.4b | **`87.2b`** | **`-7.2b`** | **`-23.8b`** | $\beta=223, r=76, 2^{73.6}$ |
| `CKKS-Boot-15-h64` | $2^{15}$ | 881 | 64 | 111.4b | 82.1b | 81.5b | **`70.4b`** | **`-11.2b`** | **`-41.1b`** | $\beta=147, r=54, 2^{51.6}$ |
| `CKKS/HElib-14-h64` | $2^{14}$ | 438 | 64 | 110.7b | 81.2b | 80.8b | **`70.0b`** | **`-10.8b`** | **`-40.7b`** | $\beta=170, r=60, 2^{57.4}$ |

**Actionable Standards Recommendation:** Deployed CKKS/BGV/BFV libraries (OpenFHE, SEAL, Lattigo, HElib) should **deprecate sparse ternary secrets with $h \le 192$ at $N \le 2^{15}$** (even at conservative $\log_2 Q = 779$) and migrate to dense ternary secrets ($h \approx 2N/3$) or increase $N$ / shrink $\log_2 Q$ by $\ge 15\%$ to restore 128-bit security against De-Clumped Dual-Hash Ring-Asymmetric MITM.

---

## 2. Reproducibility

```bash
PYTHONPATH=. .venv/bin/python research/standards_cryptanalysis/nist_pqc_ram_margins.py
PYTHONPATH=. .venv/bin/python research/standards_cryptanalysis/fhe_ring_hybrid_attack.py
PYTHONPATH=. .venv/bin/python research/standards_cryptanalysis/mldsa_linf_msis_analysis.py
PYTHONPATH=. .venv/bin/pytest -v tests/test_standards_cryptanalysis.py tests/test_lattice_cryptanalysis.py
```
