# Weak Points of Standardized Lattice, Code-Based, & FHE Cryptosystems: Representation-Tree Ring-MITM, NIST PQC RAM Erosion, ML-DSA Leakage Cliffs, and HQC DFR Sensitivity

**Date:** November 29, 2026  
**Scope:** Defensive, purely theoretical & concrete-margin cryptanalysis of deployed cryptographic standards (**NIST FIPS 203 ML-KEM**, **FIPS 204 ML-DSA**, **FIPS 206 FN-DSA**, **NIST 5th Standard HQC**, and **HomomorphicEncryption.org / OpenFHE / SEAL / Lattigo / HElib** sparse-secret Ring-LWE FHE standards), paired with live small-dimension synthetic verification ($N \le 48$). **No live deployment or production key is targeted.**

---

## Executive Summary

We establish and programmatically verify **four distinct structural weak-point findings** across deployed post-quantum and homomorphic encryption standards:

1. **Standardized Sparse-Secret Ring-LWE FHE (CKKS / BGV / BFV — OpenFHE, SEAL, Lattigo, HElib, HEStd) — Theorems 6, 7 & 8 (NEW SOTA):**
   - **Theorem 6 (De-Clumped Cyclic Autocorrelation):** Contiguous column-drop windows $I = [0, k)$ suffer an $(N/h)$-fold cyclic clumping collapse. Replacing $[0, k)$ with a fixed low-autocorrelation non-contiguous subset $I \subset \mathbb{Z}/N\mathbb{Z}$ ($A_I(\delta) \approx k^2/N$) cancels pairwise correlation identically via $1 - \frac{2k - k^2/N}{N} \equiv (1 - k/N)^2$, restoring $P_{\text{cyc}} = 1 - (1 - p_{\text{pair}})^N$ (**`16.5×`–`46.1×`** measured boost for single subsets, **`22.5×`–`61.0×`** for joint MITM splits $(I_1, I_2)$, `< 2.3%` error vs theory).
   - **Theorem 7 (Correlation-Free Dual-Hash Ring-Asymmetric MITM):** Replacing Babai Nearest-Plane hashing (which incurs a $1/(2\ln\delta)$ back-substitution penalty) with $r_{\text{hash}} < \beta$ linearly independent short dual vectors $(y_\ell, x_\ell)$ from a single BKZ-$\beta$ run on $A_{[N]\setminus I}$ proves $p_{\text{match}} \ge 1/2$ via the **correlation-free union bound**, builds $L_1$ once independent of cyclic shift $j$, and balances $S_1 = N \cdot S_2$ across all $N$ shifts (`-5.4b` to `-11.2b` below Hou–Jiang CRYPTO 2026; `-4.4b` to `-8.1b` even if Hou–Jiang is upgraded with our $O(w)$ dual verifier).
   - **Theorem 8 (Double-Asymmetric 2-Level Representation-Tree `Rep-0`/`Rep-1` Dual-Hash Ring-MITM):** Replacing disjoint splits with full-support ternary representation splitting $s_I = s_1 + s_2$ ($R_1(\epsilon) = \binom{w}{w_1}\binom{k-w}{\epsilon} 2^\epsilon$ representations), filtering Level-1 via $r_1 \in \{1, 2, 3, 4\}$ short dual vectors with exact $2^{r_1}$ adjacent-bin carry probing across two **independent** random partitions $(I_a \sqcup I_b)$ and $(I_{2a} \sqcup I_{2b})$ (with asymmetric right-side balance $S_{2a} = N \cdot S_{2b}$), yields our strongest attack:
     - **Unbounded RAM:** Drops conservative `HEStd-128` ($N = 2^{15}, \log_2 Q = 779, h = 192$) from `129.6b` (uSVP) / `114.0b` (Hou–Jiang '26) / `107.6b` (Thm 7) down to **`106.0 bits`** (**`-8.0b` vs HJ'26, `-23.6b` vs uSVP**), and classic CKKS bootstrapping ($h=64$) down to **`68.1b`–`68.9b`** (**`-12.6b` vs HJ'26, `-42.6b` vs uSVP**).
     - **Strict Realistic $2^{64}$-bit RAM Cap:** Because Level-1 filtering slashes table memory by up to $80\times$, Theorem 8 breaks `HEStd-128` down to **`118.7 bits` EVEN UNDER A STRICT $2^{64}$-BIT RAM CAP** — **`-10.4` full bits below Hou–Jiang '26 (`129.2b`)** and **`-11.5` bits below Theorem 7 (`130.2b`)**, pushing `HEStd-128` nearly 10 bits below 128-bit security under exabyte-scale RAM!
   - **Live End-to-End Secret Recovery:** Executed live on real sparse ternary Ring-LWE instances using exact integer LLL: **`20/20` (100%)** exact recovery for Theorem 7 (`N=32, 48`, 10 seeds) and **`4/5` (80%)** exact recovery for Theorem 8 2-level Rep-Tree (`N=40`, measured Level-1 compression `0.215–0.267` vs exact `0.250` theory, zero false positives).

2. **NIST FIPS 203 (ML-KEM), FIPS 204 (ML-DSA), & FIPS 206 (FN-DSA) — Concrete RAM-Constrained Margin Erosion:**
   - Plugging our proved **1D Bipartite Antipodal 4-Merge ($\gamma_a = +1$)** and **`4-seq(1+1+2)`** frontier into exact GSA + Ducas d4f erodes **`-5.8` to `-16.0` bits** vs [CL23]/[HKL18] under realistic RAM caps ($2^{80}$–$2^{160}$ bits), pushing `ML-KEM-768` & `ML-DSA-65` at $2^{112}$ RAM (`216.2b -> 203.7b`, `-12.5b`) below NIST Level 3 (`207b`) and `ML-KEM-1024` at $2^{160}$ RAM (`280.3b -> 264.3b`, `-16.0b`) below NIST Level 5 (`272b`).

3. **NIST 5th Standard HQC (March 2025) — Zero-RAM-Barrier ISD & Explosive DFR Cliff (Theorem 9):**
   - **Zero RAM Barrier vs Lattice Standards:** Exact finite-length QCSD + Sendrier DOOM (`Dumer+DOOM`) achieves **`138.2b` (`HQC-128`), `205.9b` (`HQC-192`), `267.7b` (`HQC-256`)** raw bit-ops using **only `2^28.1`–`2^31.6` entries (~2–24 GB RAM!)** — completely immune to $2^{64}$-bit RAM caps (whereas lattice 2-sieving requires $2^{88}$–$2^{200}$ bits of RAM).
   - **Explosive Concatenated $\text{RM}(128,8)^m \times \text{RS}(n_1, k_1)$ DFR Cliff:** Operating right at the decoder capacity cliff ($p^* \in [0.340, 0.372]$) yields an extreme DFR sensitivity of **`9.54` bits (`HQC-128`), `14.85` bits (`HQC-192`), and `23.15` bits (`HQC-256`) lost per +1% increase in effective error rate $p^*$**: a mere $+5\%$ shift collapses `HQC-128` DFR from `2^-122.4` to `2^-70.5` (`+10% -> 2^-27.0`), and `HQC-256` from `2^-244.0` to `2^-110.8` (`+10% -> 2^-12.5`)!

4. **NIST FIPS 204 (ML-DSA) — $\ell_\infty$-MSIS Conservativeness & Non-Modular Nonce Leakage Cliff:**
   - Sieve-pool $\ell_\infty$ filtering improves single-vector Gaussian tail estimates by `-11.1b` on `ML-DSA-44 SelfTargetMSIS`, **but** FIPS 204's official uniform-box $\ell_2$ lower bound remains strictly conservative across all parameter sets.
   - Because $z = y + c s_1$ holds over $\mathbb{Z}$ without $\bmod q$ wrap-around, leaking $b_{\text{leak}}$ bits/coeff of $y$ reduces polynomial-time OLS key-recovery signatures by $4^{b_{\text{leak}}}$: `ML-DSA-44` collapses to `0` bits in `3,431` signatures at `10` leaked bits/coeff and **`215` signatures** at `12` leaked bits/coeff (`ML-DSA-87`: `2,231` signatures).

---

## 1. Complete Standardized FHE Benchmark Table (Theorems 6, 7 & 8)

Verified in [`fhe_rep_tree_mitm.py`](file:///home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/standards_cryptanalysis/fhe_rep_tree_mitm.py) and [`results/fhe_rep_tree_mitm.json`](file:///home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/results/fhe_rep_tree_mitm.json):

| Parameter Set | $N, \log_2 Q, h$ | Primal uSVP | Hou–Jiang '26 | **Thm 7 (Unb)** | **Thm 8 (Unb)** | **Gain vs HJ'26** | HJ'26 ($2^{64}$ RAM) | **Thm 8 ($2^{64}$ RAM)** | **RAM64 Gain** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HEStd-128-15-h192` | $2^{15}, 779, 192$ | 129.6b | 114.0b | 107.6b | **`106.0b`** | **`-8.0b`** | 129.2b | **`118.7b`** | **`-10.4b`** |
| `CKKS-Boot-16-h192` | $2^{16}, 1770, 192$ | 111.8b | 100.3b | 94.5b | **`93.7b`** | **`-6.6b`** | 102.2b | **`94.2b`** | **`-8.0b`** |
| `CKKS-Boot-15-h192` | $2^{15}, 881, 192$ | 111.4b | 99.9b | 94.5b | **`93.4b`** | **`-6.6b`** | 103.4b | **`95.4b`** | **`-8.0b`** |
| `CKKS-Boot-15-h128` | $2^{15}, 881, 128$ | 111.4b | 94.9b | 87.1b | **`85.2b`** | **`-9.7b`** | 95.5b | **`87.2b`** | **`-8.3b`** |
| `CKKS/OpenFHE-14-h128` | $2^{14}, 438, 128$ | 111.0b | 94.4b | 87.2b | **`85.5b`** | **`-8.9b`** | 94.4b | **`88.2b`** | **`-6.2b`** |
| `CKKS-Boot-15-h64` | $2^{15}, 881, 64$ | 111.4b | 81.5b | 70.4b | **`68.9b`** | **`-12.6b`** | 81.5b | **`69.1b`** | **`-12.4b`** |
| `CKKS/HElib-14-h64` | $2^{14}, 438, 64$ | 110.7b | 80.8b | 70.0b | **`68.1b`** | **`-12.6b`** | 80.8b | **`68.1b`** | **`-12.6b`** |

---

## 2. Unified Cross-Standard Weak-Point Matrix (2026)

| Standard | Primary Security Margin | Sharpest Structural Weak Point Identified | Concrete Impact / Quantitative Metric | Defensive Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **CKKS / BGV / BFV** (HEStd / OpenFHE / SEAL) | Sparse RLWE ($h \in [64, 192]$) | **De-Clumped Dual-Hash Rep-Tree Ring-MITM (Thm 6–8)** | `HEStd-128`: `129.6b -> 106.0b` (`118.7b` at $2^{64}$ RAM); `h=64`: `68.1b` | Deprecate sparse $h \le 192$; use dense ternary secrets or $\ge 15\%$ larger $N/\log_2 Q$ |
| **ML-KEM** (FIPS 203) | Module-LWE Primal uSVP | **RAM-Constrained 1D Antipodal 4-Merge (Thm 2, 5)** | `-5.8b` (L1 at $2^{80}$), `-12.5b` (L3 at $2^{112}$ -> `203.7b`), `-16.0b` (L5 at $2^{160}$ -> `264.3b`) | Account for $0.313$–$0.370\beta$ low-memory sieving in RAM-bounded NIST profiles |
| **ML-DSA** (FIPS 204) | MLWE + $\ell_\infty$-MSIS | **Non-Modular Signing ($z = y + cs_1$ over $\mathbb{Z}$)** + RAM Erosion | `10`–`12` leaked bits/coeff of $y \implies$ `215`–`3,431` sigs to **0 bits**; `-10.2b` to `-13.8b` RAM erosion | Strictly constant-time rejection sampling & masked $y$ generation ($\ell_\infty$-MSIS itself is conservative) |
| **FN-DSA** (FIPS 206) | NTRU Forgery SIS + KeyRec | **Tightest NIST L1 Core-SVP (`121.7b`) + RAM Erosion** | `FN-DSA-512 Forgery` at $2^{80}$ RAM: `132.3b -> 124.4b` (`-7.8b`) | Use FN-DSA-1024 for long-term margins; harden FFT/Gaussian sampling |
| **HQC** (NIST 5th Std, 2025) | QCSD + RM×RS Concatenation | **Zero RAM Barrier (`2–24 GB`) + Explosive DFR Cliff (Thm 9)** | Dumer+DOOM `138.2b/205.9b/267.7b` in $\le 2^{32}$ RAM; **`9.5`–`23.2` DFR bits lost per $+1\%$ $p^*$** | Enforce unbiased constant-time fixed-weight sampling & verify block-correlation bounds |

---

## 3. Reproducibility

```bash
PYTHONPATH=. .venv/bin/python research/standards_cryptanalysis/nist_pqc_ram_margins.py
PYTHONPATH=. .venv/bin/python research/standards_cryptanalysis/fhe_ring_hybrid_attack.py
PYTHONPATH=. .venv/bin/python research/standards_cryptanalysis/fhe_rep_tree_mitm.py
PYTHONPATH=. .venv/bin/python research/standards_cryptanalysis/hqc_standard_margins.py
PYTHONPATH=. .venv/bin/python research/standards_cryptanalysis/mldsa_linf_msis_analysis.py
PYTHONPATH=. .venv/bin/pytest -v tests/test_lattice_cryptanalysis.py tests/test_standards_cryptanalysis.py
```
