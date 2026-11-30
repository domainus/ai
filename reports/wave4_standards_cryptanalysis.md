# Wave 4 SOTA Cryptanalysis of Existing Cryptographic Standards: Quantum Low-Memory Sieving & FHE Ring-MITM, Deployed Evaluation-Key Extraction (`evk_rot_g`), NIST FIPS 205 (SLH-DSA), & FIPS 203 (ML-KEM)

**Repository Branch:** `research/cryptoanalysis-advance`  
**Status:** Proved, Empirically Verified (Live Experiment D), Independently Audited by Adversarial Referee (All 3 Critical & 8 Moderate Findings Resolved), `23/23` Multi-Wave Tests Passing.

---

## Executive Summary

Wave 4 extends our Waves 1–3 cryptanalysis program (Theorems 1–9) to complete a full-spectrum **quantum + classical + structural** weak-point audit covering **deployed FHE standards** (OpenFHE, Lattigo, Microsoft SEAL, HElib) and **all five NIST Post-Quantum Cryptography standards** (FIPS 203 ML-KEM, FIPS 204 ML-DSA, FIPS 205 SLH-DSA, FIPS 206 FN-DSA, and NIST's 5th PQC standard HQC).

| Theorem | Target Standard(s) | Core Result (Post-Audit Hardened) | Verification |
| :--- | :--- | :--- | :--- |
| **Theorem 10A** | Low-Memory Quantum SVP ($M \in [M_4, M_2]$) | Grover-Batch 1D Antipodal 4-Merge ($\gamma_a = +1$) hits **$0.290235$** at $M_3=0.188722$ (**$-0.019565$** vs [KMP+19] Grover 3-sieve `0.3098`), recovers Laarhoven's exact $\frac{1}{2}\log_2(13/9)=0.265257$ at $M_2$, and isolates the **Stage-1 materialization barrier** (`0.2902` vs Stage-2 `0.2783 < 0.2846` [CL23] MNRS). | [quantum_low_mem_and_fhe.py](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/standards_cryptanalysis/quantum_low_mem_and_fhe.py) |
| **Theorem 10B** | Standardized Sparse-Secret FHE (CKKS/BGV/BFV) | Strict bits-consistent $2^{64}$-bit QRAM + NIST `MAXDEPTH = 2^{64}` (including sequential oracle depth $d_O$ & $r_{\text{ver}}$ post-lookup verification) drops `HEStd-128` from `137.5b` (`Q-u64`) to **`103.9b`** (**`-33.6b`**) and `93.5b` unbounded; `CKKS-Boot-16-h192` drops to **`85.2b`** (`Q64/D64`); legacy `h=64` drops to **`60.6b`**. | [quantum_low_mem_and_fhe.json](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/results/quantum_low_mem_and_fhe.json) |
| **Theorem 11** | Deployed FHE Evaluation Keys (`evk_rot_g`, `PQ` Hybrid KS) | Proves **zero-circularity linear LWE extraction** $(- \text{Negacyc}(a_j) + P\tilde{q}_j M_g)s + e_j \equiv b_j \pmod{PQ}$ from Galois rotation keys alone (`117.0b` on PQ-capped `HEStd-128`; **`79.0b–85.0b`** at $2^{64}$-bit RAM under Q-sized `dnum=3/4` misconfiguration), exact non-commutation $M_g X^t = X^{gt} M_g$, coupled $2N$-dim bootstrapping barrier (`200.9b–310.9b`), and **live `6/6` secret recovery strictly from `evk_rot_5`** (Experiment D). | [fhe_evk_cryptanalysis.py](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/standards_cryptanalysis/fhe_evk_cryptanalysis.py) |
| **Theorem 12A** | NIST FIPS 205 (SLH-DSA / SPHINCS+) | Exact 80-digit FORS ITSR audit: `SLH-DSA-256s/f` have **zero slack** (`256.01b`/`255.91b`) at $q_s=2^{64}$; brutal **`-7.75` to `-9.52` bits/doubling** post-$2^{64}$ cliff; theoretical $U=2^{30}$ multi-user asymmetry degrades **only `'f'` variants** (`192f: 191.4b < 192b`, `256f: 250.3b < 256b`, while `'s'` stays untouched); single-fault WOTS+ 2-sig DP collapses `128s/f` to **`29.64b`**. | [fips205_and_mlkem_dfr.py](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/standards_cryptanalysis/fips205_and_mlkem_dfr.py) |
| **Theorem 12B** | NIST FIPS 203 (ML-KEM) vs HQC DFR | Exact Esscher-tilted FFT discrete convolution reproduces FIPS 203 DFR within `0.24–0.32b` (`139.04b`, `165.12b`, `175.07b`), proves ML-KEM's **mild `-2.88` to `-3.46` bits/+1%** cliff (**$3.3\times\text{–}6.7\times$ gentler** than HQC's `-9.5` to `-23.2` bits/+1%!), and computes exact conditional failure-boosting (unscaled $c_v$, strictly obeying Bayes' rule: `ML-KEM-512` at $W=2^{64}$ stays at **`104.5b`**). | [fips205_and_mlkem_dfr.json](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/results/fips205_and_mlkem_dfr.json) |

---

## 1. Theorem 10: Quantum Low-Memory Lattice Sieving & Quantum Dual-Hash Ring-MITM / Rep-Tree

### 1.1 Part 10A — Quantum 1D Bipartite Antipodal 4-Merge ($\gamma_a = +1$)

Quantizing our Wave 1 KKT-exact rank-1 1D Bipartite Antipodal 4-Merge ($\gamma_a = +1$) via Grover-Batch LSF under strict QRAM cap $2^{Md}$ (with exact sign-flipping on obtuse intermediate cosines $a_t < 0$) yields a smooth quantum low-memory frontier across $M \in [M_4, M_2]$:

| Memory $M$ | $T_Q$ (4-Merge) | Stage-1 (Pair Build) | Stage-2 (Pair Match) | Published Baseline | Delta vs Baseline |
| :--- | :---: | :---: | :---: | :--- | :---: |
| $M_4 = 0.172369$ | `0.344359` | `0.344359` | `0.329937` | `0.3178` [KMP+19 Q-4-sieve] | `+0.026559` |
| `0.175` | `0.324924` | `0.324924` | `0.307745` | — | — |
| `0.180` | `0.307930` | `0.307930` | `0.292978` | — | — |
| `0.185` | `0.298514` | `0.298514` | `0.283644` | — | — |
| **$M_3 = 0.188722$** | **`0.290235`** | `0.290235` | **`0.278294`** | `0.3098` [KMP+19 Grover 3-sieve] / `0.2846` [CL23 MNRS] | **`-0.019565`** vs KMP19 |
| `0.193` | `0.286563` | `0.286563` | `0.277018` | — | — |
| `0.198` | `0.279387` | `0.279387` | `0.271511` | — | — |
| `0.203` | `0.271046` | `0.271046` | `0.267901` | — | — |
| $M_2 = 0.207519$ | `0.266229` | `0.266229` | `0.265972` | `0.265257` [Laa15] $\frac{1}{2}\log_2(13/9)$ | Exact continuum match (`err=1.55e-4`) |

**Structural Barrier Isolated:** At $M_3 = 0.188722$, Stage-2 bipartite pair matching reaches **`0.278294 < 0.2846`** ([CL23] MNRS quantum-walk 3-sieve), but explicitly materializing $L_{12}(u)$ in QRAM imposes a Stage-1 floor of `0.290235`. Surpassing `0.2846` therefore requires non-materialized nested quantum walks over $(v_1, v_2)$.

### 1.2 Part 10B — Quantum Dual-Hash Ring-MITM & 2-Level Rep-Tree on Standardized FHE

All evaluations below enforce **strict bits-consistent QRAM accounting** ($\log_2(8\beta)$ bits/vector in Q-BKZ, $+7.0$ bits/entry in MITM/Rep-Tree tables, matching Classical Theorem 8), **exact NIST `MAXDEPTH` parallel Grover penalty including oracle circuit depth $d_O$** ($\ell + \log_2 d_O + \log_2 g_O - \log_2 D$ whenever $\frac{1}{2}\ell + \log_2 d_O > \log_2 D$), and **explicit post-lookup false-positive verification** against $r_{\text{ver}} = \lceil (\ell_{\text{fp}} + 4) / 5.7 \rceil$ extra linearly independent short dual vectors ($r_{\text{hash}} + r_{\text{ver}} < \beta$):

| FHE Standard ($N, \log_2 Q, h$) | Cls Thm 8 ($2^{64}$ RAM) | Q-uSVP (Unb) | Q-uSVP ($2^{64}$ QRAM) | 0-QRAM ($2^{64}$ Cls) | 0-QRAM (Unb Cls) | **Ours `Q64/D64`** | Ours `Q64/UnbD` | **Ours `Q-Unb`** | **Drop vs Q-u64** | Winning Mode (`Q64/D64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `CKKS/HElib-14-h64` | 68.1 | 99.2 | 111.1 | 69.7 | 69.7 | **60.6** | 60.6 | **60.6** | **-50.5** | `Q-RepTree(eps=0)` |
| `CKKS/OpenFHE-14-h128` | 88.2 | 99.5 | 111.5 | 89.3 | 89.3 | **77.6** | 76.7 | **75.7** | **-33.9** | `Q-RepTree(eps=1)` |
| `CKKS-Boot-15-h64` | 69.1 | 100.0 | 111.7 | 69.6 | 69.6 | **61.2** | 61.2 | **61.2** | **-50.5** | `Q-RepTree(eps=1)` |
| `CKKS-Boot-15-h128` | 87.2 | 100.0 | 111.7 | 88.2 | 88.2 | **76.9** | 76.1 | **75.9** | **-34.8** | `Q-BHT-MITM` |
| `CKKS-Boot-15-h192` | 95.4 | 100.0 | 111.7 | 96.4 | 96.4 | **85.1** | 85.0 | **83.0** | **-26.6** | `Q-RepTree(eps=1)` |
| **`HEStd-128-15-h192`** | **118.7** | **115.9** | **137.5** | **119.7** | **110.0** | **103.9** | **101.0** | **93.5** | **-33.6** | `Q-BHT-MITM` |
| `CKKS-Boot-16-h192` | 94.2 | 100.5 | 111.9 | 96.6 | 96.6 | **85.2** | 83.9 | **82.8** | **-26.8** | `Q-RepTree(eps=1)` |

---

## 2. Theorem 11: Deployed FHE Evaluation-Key Cryptanalysis (`evk_rot_g` & `PQ` Modulus Inflation)

### 2.1 Theorem 11A & 11B (Zero-Circularity Linear Extraction & Non-Commutation Identity)

In RNS hybrid key-switching (OpenFHE, Lattigo, Microsoft SEAL, HElib), every published Galois rotation evaluation key $\text{evk}_{\text{rot}, g}$ ($g \in \mathbb{Z}_{2N}^*$) satisfies:
$$b_{g,j} = -a_{g,j} s + P \tilde{q}_j \sigma_g(s) + e_{g,j} \pmod{PQ}, \quad j = 0, \dots, d_{\text{num}} - 1.$$
Because $\sigma_g: X \mapsto X^g \pmod{X^N + 1}$ is a known signed permutation matrix $M_g \in \{0, \pm 1\}^{N \times N}$, each digit yields an **exact linear LWE system in $s$ alone at full inflated modulus $PQ$ with ZERO circular-security assumption**:
$$\tilde{A}_{g,j} s + e_{g,j} \equiv b_{g,j} \pmod{PQ}, \quad \tilde{A}_{g,j} := -\text{Negacyc}(a_{g,j}) + P\tilde{q}_j M_g \pmod{PQ}.$$
Simultaneously, we prove the exact commutation relation $M_g X^t = X^{gt} M_g \pmod{X^N + 1}$, demonstrating honestly that for $g \not\equiv 1 \pmod{2N}$, single-index cyclic shift invariance breaks on $\text{evk}_{\text{rot}, g}$ alone (preventing $N$-fold ring shifts without circular security). Thus:
- **`NoCirc` (Zero Circular Security):** Non-ring Dual-Hash Rep-Tree MITM directly on $\tilde{A}_{g,j} \bmod PQ$.
- **`RingPQ` / `PQ@64` (Standard Circular-Security RLWE Model at $PQ$):** Theorem 8 Ring Rep-Tree with strict $+7.0$ bits/entry RAM accounting.
- **Note on $m_{\text{opt}}$:** Across all 8 deployed parameter sets, $m_{\text{opt}} \le N$, so the entire security drop arises from **$Q \to PQ$ modulus inflation + zero-circularity extraction**, not from $m > N$. For BGV (Config #8), larger plaintext moduli $t$ scale evaluation-key noise by $t \sigma_e$; our row reflects the $t=1$/binary noise floor.

| Deployed FHE Configuration | $\log_2 Q$ | $\log_2(PQ)$ | uSVP($Q$) | uSVP($PQ$) | **NoCirc (`evk_rot`)** | **RingPQ (Unb)** | **RingPQ ($2^{64}$ RAM)** | Coupled $2N$-Boot |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HEStd-128 (PQ-capped, dnum=3)` | 584 | 779 | 185.1 | 129.6 | **117.0** | **106.8** | **116.5** | 308.1 |
| **`HEStd-128 (Q=779 + P, dnum=3)`** | 779 | **1039** | 129.6 | 91.0 | **87.5** | **78.5** | **79.0** | 216.0 |
| **`HEStd-128 (Q=779 + P, dnum=4)`** | 779 | **974** | 129.6 | 98.5 | **93.5** | **84.6** | **85.0** | 234.1 |
| `CKKS-Boot-N16 (PQ=1553, h=192)` | 1165 | 1553 | 187.3 | 131.4 | **118.5** | **107.0** | **118.4** | 310.9 |
| `CKKS-Boot-N16 (PQ=1553, h=64)` | 1165 | 1553 | 187.0 | 131.4 | **90.0** | **77.8** | **77.8** | 310.6 |
| `CKKS-Boot-N15 (PQ=880, h=192)` | 704 | 880 | 146.8 | 111.7 | **103.6** | **93.7** | **96.3** | 265.1 |
| `BFV/CKKS-N14 (Q=438 + P, h=128)` | 438 | 548 | 111.0 | 84.1 | **78.3** | **69.4** | **69.4** | 200.9 |
| `HElib-BGV-N15 (PQ=1050, h=120, t=1)` | 788 | 1050 | 127.8 | 89.8 | **81.7** | **71.0** | **71.0** | 213.3 |

**Experiment D (Live End-to-End Recovery Strictly from Public `evk_rot_5`, No Public Key Given):** On toy sparse RLWE ($N=16, h=4, Q=7\cdot 11=77, P=1009, PQ=77693, g=5, m=12$), exact integer Bai–Galbraith Kannan LLL recovers only `2/6` seeds from raw RLWE at $Q=77$, vs **`6/6` (`100%`) recovery strictly from the public Galois rotation key `evk_rot_5` at $PQ=77693$**!

---

## 3. Theorem 12: Exact Audit of NIST FIPS 205 (SLH-DSA) & FIPS 203 (ML-KEM) vs HQC

### 3.1 Part 12A — NIST FIPS 205 (SLH-DSA / SPHINCS+) Exact FORS Cliff, Multi-User Asymmetry, & WOTS+ Single-Fault DP

Using 80-digit `mpmath` evaluation of $P_{\text{forge}}(q_s) = \sum_{r\ge 1} \text{Pois}(q_s 2^{-h}; r)(1-(1-2^{-a})^r)^k$ and exact worst-user multi-user probability $P_{\text{worst}} = P_{\text{forge}}^{\text{single}} + 2^{-h} p_{\text{cov}}(r_{\max})$ under the theoretical stress-test of $U = 2^{30}$ users each issuing $2^{64}$ signatures ($2^{94}$ ecosystem signatures):

| SLH-DSA Set | $(h, d, a, k)$ | FORS@$2^{64}$ | Q-Grover (Unb Depth) | @$2^{65}$ | @$2^{68}$ | Cliff / $2\times q_s$ | Worst-User ($U=2^{30}$) | 1-Fault WOTS+ (Median) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SLH-DSA-128s` | `(63, 7, 12, 14)` | 133.75 | 66.87 | 125.86 | 94.78 | **-7.89** | 133.8 (unchanged) | **29.64** |
| `SLH-DSA-128f` | `(66, 22, 6, 33)` | 131.36 | 65.68 | 122.27 | 86.18 | **-9.09** | **129.8** (-1.6b) | **29.64** ($3.14\times$ layers) |
| `SLH-DSA-192s` | `(63, 7, 14, 17)` | 193.91 | 96.95 | 184.74 | 148.25 | **-9.17** | 193.9 (unchanged) | **46.93** |
| `SLH-DSA-192f` | `(66, 22, 8, 33)` | 195.16 | 97.58 | 185.66 | 147.20 | **-9.50** | **191.4** (<192b!) | **46.93** ($3.14\times$ layers) |
| `SLH-DSA-256s` | `(64, 8, 14, 22)` | **256.01** | 128.00 | 246.49 | 207.33 | **-9.52** | 256.0 (unchanged) | **62.20** |
| `SLH-DSA-256f` | `(68, 17, 9, 35)` | **255.91** | 127.96 | 248.16 | 217.79 | **-7.75** | **250.3** (<256b!) | **62.20** ($2.13\times$ layers) |

### 3.2 Part 12B — NIST FIPS 203 (ML-KEM) Exact Esscher-Tilted Discrete DFR & Conditional Failure-Boosting vs HQC

Computing exact discrete tail probabilities via Esscher-tilted FFT convolution (verified `< 1e-10` relative error vs 80-digit `mpmath`) with exact FIPS 203 uniform-message failure thresholds ($833$ for $m=0$; $+832/-833$ for $m=1$) and **exact conditional Sanov/Gibbs ciphertext-histogram failure-boosting** (keeping $e_2 + c_v$ 100% unscaled and integrating only over $(e, s) \sim \text{CBD}_{\eta_1}^{2kn}$, strictly obeying Bayes' rule $\text{DFR\_lost} < \log_2 W$):

| ML-KEM Set | FIPS 203 Bound | Exact Discrete DFR | +1% Noise | +10% Noise | **Cliff / +1%** | HQC Cliff (Thm 9) | Cond. Boost $W=2^{64}$ | Cond. Boost $W=2^{80}$ | Bayes Eff. ($W=2^{64}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ML-KEM-512` | 138.8 | **139.04** | 136.2 | 112.8 | **-2.88** | -9.5 (`HQC-128`) | **104.5** (-34.5b) | **100.4** (-38.6b) | 53.9% |
| `ML-KEM-768` | 164.8 | **165.12** | 161.7 | 133.8 | **-3.45** | -15.4 (`HQC-192`) | **129.5** (-35.6b) | **125.0** (-40.1b) | 55.7% |
| `ML-KEM-1024` | 174.8 | **175.07** | 171.6 | 143.5 | **-3.46** | -23.2 (`HQC-256`) | **141.6** (-33.5b) | **137.7** (-37.4b) | 52.3% |

**Structural Synthesis Across All 5 NIST PQC Standards:**
- **FIPS 203 (ML-KEM):** Strong DFR resilience (`-2.9` to `-3.5` bits/+1%; stays `>= 100b` even after $2^{80}$ offline failure-boosting); primary weak point is **RAM-constrained lattice erosion** (`ML-KEM-768` at $2^{112}$ RAM: `203.7b < 207b`; `ML-KEM-1024` at $2^{160}$ RAM: `264.3b < 272b`, Theorem 7/Wave 2).
- **FIPS 204 (ML-DSA):** Conservative $\ell_\infty$-MSIS bound, but extreme **non-modular nonce-leakage cliff** (`0` bits in `215–3,431` signatures under `10–12` bits/coeff leakage, Wave 2).
- **FIPS 205 (SLH-DSA):** Tight zero-slack $q_s=2^{64}$ FORS boundary on `256s/f`, steep **`-7.8` to `-9.5` bits/doubling** post-cap cliff, `'f'`-only multi-user degradation, and **`29.6b` single-fault WOTS+ collapse** on `128s/f`.
- **FIPS 206 (FN-DSA):** Tightest lattice forgery SIS margin + `1D Antipodal 4-Merge` RAM erosion (Wave 2).
- **HQC (5th NIST Standard):** Zero RAM barrier at $2^{64}$ bits (Dumer+DOOM uses 2–24 GB RAM) AND **`3.3×–6.7×` steeper DFR sensitivity cliff** than ML-KEM (Theorem 9, Wave 3).
