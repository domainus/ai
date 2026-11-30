# Physical / Side-Channel / Fault Cryptanalysis of NIST PQC Standards & Complete Concrete Cryptanalysis of NIST Round 3 QR-UOV

**Branch:** `research/pqc-physical-sifa-qruov`  
**Package:** [`research/pqc_sifa_qruov/`](../research/pqc_sifa_qruov/)  
**Canonical Results:** [`results/pqc_sifa_qruov_results.json`](../results/pqc_sifa_qruov_results.json)  
**Test Suite:** [`tests/test_pqc_sifa_qruov.py`](../tests/test_pqc_sifa_qruov.py) (**12/12 passed on CPU**)  
**Adversarial Audit:** [`audits/AUDIT_pqc_physical_sifa_qruov.md`](../audits/AUDIT_pqc_physical_sifa_qruov.md) (`PASS_WITH_CAVEATS`)  
**Compute:** Strictly defensive/theoretical cryptanalysis on CPU (deterministic seeds, zero GPU disturbance).

---

## Executive Summary

While NIST's standardized post-quantum lattice primitives (`FIPS 203 ML-KEM`, `FIPS 204 ML-DSA`, `FIPS 206 FN-DSA`) and the surviving `NISTIR 8610` Round 3 Additional Digital Signature candidates exhibit strong mathematical security against black-box classical and quantum attacks, **2026 physical/fault/side-channel cryptanalysis** and **structured quotient-ring lifting** create razor-sharp security cliffs that govern real-world deployment margins:

1. **Keyber (`ePrint 2026/2766`) Single-Fault ML-KEM KeyGen SIFA (Section 1):**
   - A **single time-domain fault** during `ML-KEM.KeyGen` ($\mathbf{t}' = \mathbf{A}\mathbf{s} + \mathbf{e} + \boldsymbol{\delta}_e$) permanently poisons `ek` while leaving the public matrix $\mathbf{A}$ intact. Local ciphertext filtering isolates ciphertexts where $(\boldsymbol{\delta}_e^T \mathbf{r})$ peaks at a unique coordinate $j^*$, turning standard 1-bit Fujisaki–Okamoto (FO) implicit-rejection key confirmation into noiseless linear half-space inequalities with **ZERO further faults**.
   - **Live CPU Verification:** On authentic negacyclic ML-KEM rings $\mathcal{R}_{32} = \mathbb{Z}_{3329}[X]/(X^{32}+1)$ ($d = 128$) and $\mathcal{R}_{64} = \mathbb{Z}_{3329}[X]/(X^{64}+1)$ ($d = 256$) with FIPS 203 `Compress_d`/`Decompress_d` and $\text{CBD}_\eta$, our annealed Probit-MAP + discrete-polish solver achieves **`100.0%` exact full `(s, e)` key recovery (`3/3` seeds on both rings)** with **`0.0%` secondary-flip contamination** (`1,600–2,000` queries on $\mathcal{R}_{32}$, `4,200` on $\mathcal{R}_{64}$).
   - **Full FIPS 203 Model & Two Structural Findings:** Our exact analytical + $n=256$ negacyclic Monte-Carlo model reproduces Keyber's **`0.24%–27.1%`** usable filtering band (`0.2438%` for ML-KEM-512 $w=1$; `27.0668%` analytical / `27.875%` MC for ML-KEM-768/1024 $w=2$) and **`14,336 / 21,504 / 28,672` ($\le 30{,}000$) inequalities**. We additionally prove two concrete hardware constraints: (i) a single-slot **NTT-domain** fault oversaturates (`RMS = 709.3 mod 3329`), forcing a pre-NTT time-domain injection, and (ii) contiguous multi-coefficient bursts ($w \in \{4, 8\}$) suffer a **`2.3×–5.2×` negacyclic autocorrelation penalty** relative to i.i.d. binomial filtering.

2. **Asiacrypt 2026 Noise-Tolerant Parallel Soft-Analytic BP-PCO (Section 2):**
   - Implementing exact vectorized Sum-Product Belief Propagation over degree-$L \in \{2, 3\}$ ML-KEM PCO factor graphs (`Hermelink–Mårtensson–Tran`, `ePrint 2025/1496`), we prove symbolically (Theorem 2) that BSC($\epsilon$) capacity scales as $\frac{2}{\ln 2}(1/2 - \epsilon)^2$, forcing $\Theta((1/2-\epsilon)^{-2})$ query scaling.
   - **Live CPU Benchmark ($N=64, \eta=2$):** At extreme noise $\epsilon = 0.40$ (**only 10% advantage over random coin flip**), classical Hard-Decision PCO collapses to **`39.1%`**, whereas Parallel Soft-BP ($L=2$, continuous LLR) achieves **`100.0%` exact secret recovery** (`15,424` queries = `3.19×` Shannon bound), and even at $\epsilon = 0.45$ (**5% bias**), Parallel Soft-BP still recovers **`95.3%` (`61/64` coeffs)** vs **`28.1%`** for Hard-Decision PCO and **`68.8%`** for single-coeff Soft-Bayes ($L=1$).

3. **NIST Round 3 `QR-UOV` — Completing 8/8 (100%) Surviving NISTIR 8610 Round 3 Signature Coverage (Section 3):**
   - Following the July 29, 2026 HAWK withdrawal, `QR-UOV` is the **8th and final** surviving NISTIR 8610 Round 3 additional signature candidate (completing **8/8 = 100%** fleet coverage alongside `UOV`, `MAYO`, `SNOVA`, `SQIsign`, `FAEST`, `SDitH`, and `MQOM`).
   - We verify **0-byte exact** public-key and signature size formulas against the official spec (`qruov1q7L10`: `20,641B` PK / `331B` Sig; `qruov1q31L3`: `23,641B` PK / `157B` Sig) and evaluate all **12 official odd-characteristic parameter sets** ($q \in \{7, 31, 127\}, \ell \in \{3, 10\}$, Cat I/III/V) across Direct Hybrid XL, Base/Lifted Kipnis–Shamir, Base/Lifted Rectangular MinRank (Support Minors), Quotient-Ring Lifted Reconciliation, and Base/Lifted Intersection.
   - **Core Quantitative Finding:** All 12 sets satisfy their NIST Cat I/III/V classical bit-gate targets (`143 / 207 / 272b`), with **Quotient-Ring Lifted Reconciliation** ($m$ quadratic equations in $V = v/\ell$ variables over $A = \mathbb{F}_{q^\ell}$) acting as the universal tightest bottleneck (`+3.54b` to `+12.2b` margin). The NISTIR primary recommended $q=127, \ell=3$ sets hold the healthiest margins (`+12.2b / +11.6b / +8.8b`), whereas the compact-PK $q=31, \ell=10$ Level V set (`qruov5q31L10`) sits tightest at **`+3.54b` (`275.5b` vs `272b`)**.
   - **Live Toy QR-UOV Oil-Subspace Recovery & Char-2 Collapse:** We execute exact quotient-ring lifting $\Phi_W^{-1}$ over $\mathbb{F}_7[x]/(x^3-3x-1)$ and $\mathbb{F}_{31}[x]/(x^3-x-1)$, achieving **`100%` exact oil-subspace recovery** via Cayley–Hamilton Kipnis–Shamir ($\operatorname{im}(h(G)) = \mathcal{O}$ on balanced $V=M=3$), proving the **live $k=1$ lifted Rectangular MinRank rank drop** ($5 \to 3 = V$ over $A$ vs $6 \to 6$ zero drop over $\mathbb{F}_7$) on unbalanced $V=3, M=2, m=6$, executing **100% blind unbalanced recovery**, and demonstrating live **characteristic-2 polar-block annihilation** (`0` nonzero diagonal entries mod 2 vs `31` mod 7).

4. **FIPS 204 ML-DSA & FIPS 206 FN-DSA Physical Fragility Cliffs (Section 4):**
   - **ML-DSA Live 1-Fault DFA ($\mathbb{Z}_{8380417}[X]/(X^{32}+1)$):** Deterministic signing collapses to **`0.0` bits from ONE single fault** (`5/5 = 100%` exact recovery of both $\mathbf{s}_1$ and $\mathbf{s}_2$ via exact NTT inversion of $c - c'$), while Hedged mode completely blocks 1-fault DFA (`0/5 = 0%`). However, Hedged mode remains vulnerable to (a) RNG/SHAKE zeroing (3 faults $\to$ `0b`), (b) partial-nonce-zeroing Correction Faults (`14/17b` zeroed collapses `ML-DSA-44` to `0b` in `8` faulted signatures), and (c) **SIFA on rejection-sampling aborts** (`74.0%–80.4%` abort rate across ML-DSA-44/65/87), which **100% bypasses Verify-After-Sign (`0%` VAS detection)**.
   - **FN-DSA (`Falcon-512`/`1024`) `SamplerZ` Single-Trace Entropy Cliff:** Exact discrete-Gaussian entropy calculations ($\sigma_{\text{mid}} = 1.55\text{--}1.65$, $H(Z) = 2.68$ bits/leaf) show sign/zero leakage (`L1`) drops conditional entropy to `1.19b` (`4.39×` variance collapse; SymPy Theorem 6 proves exact continuous half-normal factor $\frac{\pi}{\pi - 2} = 2.752\times$), CDT/BerExp timing (`L2`) drops it to `0.68b`, and joint FP-exponent + sign leakage (`L3`) collapses conditional entropy to **`0.090` bits/leaf (`124.9×` variance collapse)** — triggering a **single-trace ($N=1$) entropy cliff**. Live toy recovery over $\mathbb{Z}_{12289}[X]/(X^{32}+1)$ recovers **`62.5%`** of the secret NTRU trapdoor in **1 trace**, **`94.8%`** in **2 traces**, and **`100.0%` exact trapdoor recovery (`3/3`) in 3 traces with ZERO BKZ lattice reduction**.

---

## 1. Keyber (`ePrint 2026/2766`) Single-Fault ML-KEM KeyGen SIFA

### 1.1 Exact Signal-Amplification Algebra & Filtering Optimum (Theorem 1 — SymPy Verified)
During `ML-KEM.KeyGen`, injecting a single time-domain fault $\boldsymbol{\delta}_e$ into $\mathbf{e}$ produces a permanently poisoned encapsulation key $\mathbf{t}' = \mathbf{A}\mathbf{s} + \mathbf{e} + \boldsymbol{\delta}_e \pmod{q}$ ($q = 3329$) while keeping the matrix seed $\rho$ (hence $\mathbf{A}$) unmodified. When the adversary locally encapsulates a fresh plaintext $m \in \{0, 1\}^n$ with randomness $(\mathbf{r}, \mathbf{e}_1, e_2)$ and compression rounding errors $(\mathbf{c}_u, c_v)$, **Theorem 1** (proved symbolically in [`symbolic_proofs.py`](../research/pqc_sifa_qruov/symbolic_proofs.py)) shows exact cancellation of $\mathbf{A}$:
$$w - \lfloor q/2 \rceil m = v - \mathbf{s}^T \mathbf{u} - \lfloor q/2 \rceil m = \underbrace{\boldsymbol{\delta}_e^T \mathbf{r}}_{\text{known signal } D} + \underbrace{\mathbf{e}^T \mathbf{r} - \mathbf{s}^T (\mathbf{e}_1 + \mathbf{c}_u)}_{\text{linear secret form } \mathbf{a}^T \mathbf{x}} + \underbrace{e_2 + c_v}_{\text{known offset } b}.$$
Because the attacker knows $D$, $b$, and the exact negacyclic linear feature row $\mathbf{a} \in \mathbb{Z}^{2kn}$ locally before calling `Decaps`, filtering for ciphertexts where $|D_{j^*}| \in [T_{\text{peak}}, 900]$ at a unique index $j^*$ while $\max_{i \neq j^*} |D_i| \le T_{\text{safe}}$ isolates decryption failure strictly to coordinate $j^*$. For i.i.d. coordinate peak probability $p$, the single-peak filter yield $f(p) = n p (1 - p)^{n-1}$ achieves its unique interior maximum (SymPy-proved) at $p^* = 1/n$ with $P_{\max}(n) = (1 - 1/n)^{n-1} \to e^{-1} \approx 36.79\%$.

### 1.2 Live CPU End-to-End Key Recovery on $\mathcal{R}_{32}$ and $\mathcal{R}_{64}$
Using [`mlkem_keyber_sifa.py`](../research/pqc_sifa_qruov/mlkem_keyber_sifa.py), we inject **exactly 1 KeyGen fault** (`delta_e[0,0] = 277`) and **0 Decaps faults**, filtering locally on single-peak isolation and threshold centering ($|t| \le 1.5\,\sigma_{\text{lhs}}$):

| Ring & Secret Dim ($2kn$) | Faults (KeyGen / Decaps) | Filtered Queries | Mean Filter Yield | Contamination | Probit-MAP Exact Recovery | Failure-Only SIFA Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\mathbb{Z}_{3329}[X]/(X^{32}+1)$ ($d=128, \eta_1=3$) | **1 / 0** | 2,000 | 10.00% | **0.00%** | **100.0% (`3/3` seeds)** | 50.0% (vs 25% rand) |
| $\mathbb{Z}_{3329}[X]/(X^{64}+1)$ ($d=256, \eta_1=3$) | **1 / 0** | 4,200 | 9.70% | **0.00%** | **100.0% (`3/3` seeds)** | 51.0% (vs 25% rand) |

### 1.3 Full FIPS 203 ML-KEM-512 / 768 / 1024 Filtering Yield & Query Projections

| FIPS 203 Set | Secret Dim $2kn$ | Honest $\sigma_{\text{sec}}$ | $w=1$ Yield (Ana / MC) | Optimal $w=2$ Yield (Ana / MC) | $w=8$ Yield (Ana / MC) | Est. Keyber Ineqs | Local Encaps ($\log_2$, best $w$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ML-KEM-512** ($\eta_1=3$) | 1,024 | 78.77 | **0.244%** / 0.175% | **2.46%** / 2.48% | 1.71% / 0.35% | **14,336** | $2^{18.87}$ |
| **ML-KEM-768** ($\eta_1=2$) | 1,536 | 76.29 | ~0% ($<10^{-11}$) | **27.07%** / 27.88% | 2.27% / 0.10% | **21,504** | $2^{15.99}$ |
| **ML-KEM-1024** ($\eta_1=2$) | 2,048 | 56.36 | ~0% ($<10^{-11}$) | **27.07%** / 27.88% | 8.49% / 1.63% | **28,672** | $2^{16.41}$ |

Two physical-attack constraints emerge directly from our model:
- **NTT-Slot Oversaturation:** A single-slot fault in $\hat{\mathbf{e}}$ (NTT domain) expands via INTT to a dense vector of RMS `709.3` mod $3329$, destroying single-peak filtering (`~100%` multi-bit failure). Keyber strictly targets pre-NTT time-domain sampling (`SamplePolyCBD`).
- **Contiguous Burst Autocorrelation:** For $w \in \{4, 8\}$ contiguous fault bursts, adjacent coordinates of $\boldsymbol{\delta}_e^T \mathbf{r}$ overlap strongly, depressing Monte-Carlo yield `2.3×–5.2×` below the i.i.d. binomial prediction; non-contiguous bursts or $w=2$ ($\text{CBD}_4$ tail $2/2^8 = 1/128 \implies 2(127/128)^{255} = 27.07\%$) avoid this penalty.

![Keyber SIFA live recovery and full FIPS 203 yields](figures/pqc_sifa_keyber_filtering_and_recovery.png)

---

## 2. Asiacrypt 2026 Noise-Tolerant Parallel Soft-Analytic BP-PCO

Building on Hermelink–Mårtensson–Tran (`ePrint 2025/1496` / Asiacrypt 2026), we evaluate chosen-ciphertext Plaintext-Checking Oracle (PCO) attacks under severe physical noise $\epsilon \in [0, 0.45]$ where masked hardware leaves only a slight oracle bias $\delta = \frac{1}{2} - \epsilon$. **Theorem 2** (SymPy-proved) establishes the exact Taylor expansions:
$$\text{LLR}(y=1) = \ln\!\frac{1-\epsilon}{\epsilon} = 4\delta + \frac{16}{3}\delta^3 + O(\delta^5), \qquad C(\epsilon) = 1 - H_2(\tfrac{1}{2}-\delta) = \frac{2}{\ln 2}\delta^2 + O(\delta^4),$$
implying the information-theoretic query lower bound $Q_{\min}(\epsilon) = H(\mathbf{s}) / C(\epsilon) = \Theta(\delta^{-2})$.

### Live CPU Factor-Graph BP Benchmark ($N = 64$ ML-KEM Coeffs, $\eta = 2$, $H(\mathbf{s}) = 130.0$ bits)

| Noise $\epsilon$ | Oracle Bias $\frac{1}{2}-\epsilon$ | Query Budget $Q$ | Shannon $Q_{\min}$ | Classical Hard PCO | Soft-Bayes ($L=1$) | Parallel BP ($L=2$, BSC) | Parallel BP ($L=2$, Cont. LLR) | Parallel BP ($L=3$, BSC) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | 50% | 384 | 137.5 | 100.0% | 100.0% | 93.8% | 92.2% | 96.9% |
| `0.05` | 45% | 576 | 194.1 | 95.3% | 96.9% | **100.0%** | 95.3% | **100.0%** |
| `0.15` | 35% | 1,088 | 357.5 | 68.8% | 85.9% | 89.1% | **98.4%** | 96.9% |
| `0.25` | 25% | 2,368 | 741.8 | 59.4% | 93.8% | 96.9% | **100.0%** | 98.4% |
| `0.35` | 15% | 6,784 | 2,128.0 | 35.9% | 90.6% | 95.3% | **100.0%** | 98.4% |
| **`0.40`** | **10%** | **15,424** | **4,832.9** | **39.1%** | 92.2% | 89.1% | **100.0%** | — |
| **`0.45`** | **5%** | **35,968** | **19,437.4** | **28.1%** | 68.8% | **95.3%** | **95.3%** | — |

At $\epsilon = 0.40$–$0.45$, Hard-Decision PCO disintegrates to random noise (`28.1%–39.1%`), whereas Parallel Soft-Analytic BP retains **`95.3%–100.0%`** key recovery within `1.85×–3.19×` of the exact Shannon capacity bound. Scaling to full `ML-KEM-768` ($768$ secret coefficients), continuous Soft-LLR BP requires ~$2.3 \times 10^4$ queries at $\epsilon = 0.25$, ~$1.5 \times 10^5$ queries at $\epsilon = 0.40$, and ~$6.0 \times 10^5$ queries at $\epsilon = 0.45$.

![Soft-Analytic Parallel BP-PCO noise tolerance and query scaling](figures/pqc_sifa_bp_pco_noise_tolerance.png)

---

## 3. Concrete Cryptanalysis of NIST Round 3 QR-UOV (8/8 = 100% NISTIR 8610 Coverage)

### 3.1 Completing 8/8 Surviving NISTIR 8610 Round 3 Additional Signature Candidates
Following the July 29, 2026 withdrawal of `HAWK` (independently audited in `research/algebraic_lattice/`), exactly **8 candidates** survive in NISTIR 8610 Round 3. This work supplies the final candidate (`QR-UOV`), bringing repository fleet coverage to **8/8 (100%)**:

| # | Round 3 Candidate | Family | Repository Cryptanalysis Module |
| :-: | :--- | :--- | :--- |
| 1–3 | `UOV`, `MAYO`, `SNOVA` | Multivariate | `research/multivariate_cryptanalysis/` |
| 4 | `SQIsign v3.0` | Isogeny | `research/isogeny_sqisign/` |
| 5–7 | `FAEST v3.0`, `SDitH v3.0`, `MQOM v2.1/v3.0` | VOLEitH / MPCitH | `research/mpcith_voleith/` |
| **8** | **`QR-UOV`** | **Multivariate (Quotient Ring)** | **`research/pqc_sifa_qruov/` (THIS WORK)** |

### 3.2 Quotient-Ring Symmetrizer Algebra & Characteristic-2 Collapse (Theorems 3–4)
QR-UOV embeds quadratic maps into symmetric block matrices over $A = \mathbb{F}_q[x]/(f(x)) \cong \mathbb{F}_{q^\ell}$ using an odd prime $q \in \{7, 31, 127\}$ and an irreducible trinomial $f(x) = x^\ell - c x^k - 1$. **Theorem 3** (SymPy-proved) verifies irreducibility of all 4 official trinomials and proves symbolically in $\mathbb{Z}[c]$ that the involutory block-antidiagonal matrix $W = \operatorname{block\_diag}(J_k, J_{\ell-k})$ satisfies:
$$W^T = W, \quad W^2 = I_\ell, \quad W C_f = C_f^T W \implies \Phi_W^f(a) := W \Phi^f(a) \in \operatorname{Sym}_\ell(\mathbb{F}_q)\ \ \forall a \in A,$$
with exact conjugation invariance $\Phi^f(a)^T \Phi_W^f(b) \Phi^f(d) = \Phi_W^f(a b d)$ and exact lifting inverse $\Phi_W^{-1}(B) = (W B)_{:,0}$. Consequently, every public matrix $P_i = T^T F_i T \in \operatorname{Sym}_n(\mathbb{F}_q)$ lifts losslessly into $\tilde{P}_i = \tilde{T}^T \tilde{F}_i \tilde{T} \in \operatorname{Sym}_N(A)$ ($N = V + M = n/\ell$), where **every oil vector $\mathbf{o} \in \mathcal{O} \subset A^N$ vanishes identically in $A$**: $\mathbf{o}^T \tilde{P}_i \mathbf{o} = 0 \in A$ for all $i = 1, \dots, m$ (**Theorem 4**). In characteristic 2, $\Phi_W^f(a) + \Phi_W^f(a)^T = 2 \Phi_W^f(a) \equiv 0 \pmod 2$ annihilates every diagonal polar block — explaining why QR-UOV strictly requires odd $q$ (which simultaneously immunizes it against characteristic-2 exterior-algebra Wedge attacks $R^{(2)}$).

### 3.3 Exact 12-Set Concrete Security Atlas (Wiedemann NIST Bit-Gates)

| Parameter Set | Cat | $(q, v, m, \ell)$ | $(V, M)$ | PK / Sig (B) | Direct XL ($\mathbb{F}_q$) | KS ($\mathbb{F}_{q^\ell}$) | MinRank ($\mathbb{F}_q$) | MinRank ($\mathbb{F}_{q^\ell}$) | **Recon ($\mathbb{F}_{q^\ell}$)** | Intersect ($\mathbb{F}_{q^\ell}$) | **Margin vs NIST** |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qruov1q7L10` | I | $(7, 740, 100, 10)$ | $(74, 10)$ | `20,641` / `331` | 210.5 | 1825.3 | 16671.2 | 433.3 | **148.4** | 1992.0 | **`+5.4b`** |
| `qruov1q31L3` | I | $(31, 165, 60, 3)$ | $(55, 20)$ | `23,641` / `157` | 165.7 | 546.5 | 2492.6 | 267.9 | **147.3** | 664.0 | **`+4.3b`** |
| `qruov1q31L10` | I | $(31, 600, 70, 10)$ | $(60, 7)$ | `12,266` / `435` | 190.1 | 2655.0 | 26802.2 | 411.4 | **148.0** | 2834.9 | **`+5.0b`** |
| `qruov1q127L3` ★ | I | $(127, 156, 54, 3)$ | $(52, 18)$ | `24,256` / `200` | 162.0 | 739.9 | 3263.7 | 273.3 | **155.2** | 862.0 | **`+12.2b`** |
| `qruov3q7L10` | III | $(7, 1100, 140, 10)$ | $(110, 14)$ | `55,149` / `489` | 283.6 | 2725.2 | 24759.2 | 644.1 | **213.9** | 2964.7 | **`+6.9b`** |
| `qruov3q31L3` | III | $(31, 246, 87, 3)$ | $(82, 29)$ | `70,984` / `233` | 229.1 | 815.6 | 3699.3 | 384.5 | **213.9** | 979.4 | **`+6.9b`** |
| `qruov3q31L10` | III | $(31, 890, 100, 10)$ | $(89, 10)$ | `34,399` / `643` | 256.7 | 3944.7 | 39735.5 | 633.6 | **212.6** | 4192.7 | **`+5.6b`** |
| `qruov3q127L3` ★ | III | $(127, 228, 78, 3)$ | $(76, 26)$ | `71,892` / `292` | 223.3 | 1076.8 | 4762.9 | 372.1 | **218.6** | 1243.6 | **`+11.6b`** |
| `qruov5q7L10` | V | $(7, 1490, 190, 10)$ | $(149, 19)$ | `135,407` / `662` | 374.0 | 3681.0 | 33520.4 | 854.1 | **276.5** | 3981.8 | **`+4.5b`** |
| `qruov5q31L3` | V | $(31, 324, 114, 3)$ | $(108, 38)$ | `158,421` / `306` | 288.6 | 1069.4 | 4860.6 | 580.1 | **275.7** | 1278.9 | **`+3.7b`** |
| `qruov5q31L10` | V | $(31, 1120, 120, 10)$ | $(112, 12)$ | `58,532` / `807` | 305.3 | 4986.0 | 55541.0 | 814.8 | **275.5** | 5286.4 | **`+3.5b`** |
| `qruov5q127L3` ★ | V | $(127, 306, 105, 3)$ | $(102, 35)$ | `173,676` / `392` | 289.4 | 1434.5 | 6376.6 | 562.8 | **280.8** | 1640.8 | **`+8.8b`** |

*(★ = NISTIR primary recommended sets. NIST Cat I/III/V classical bit-gate targets: `143 / 207 / 272` bits.)*

### 3.4 Live Toy QR-UOV Quotient-Ring Oil-Subspace Recovery Results
1. **Balanced Quotient-Ring Lifted Kipnis–Shamir ($V=M=3, \ell=3 \implies n=18 \to N=6$):** On both $\mathbb{F}_7[x]/(x^3-3x-1)$ and $\mathbb{F}_{31}[x]/(x^3-x-1)$, lifting via $\Phi_W^{-1}$ collapses dimension $3\times$, produces an exact perfect-square characteristic polynomial $p_G(t) = h(t)^2$ over $A$, and recovers **100% of the exact secret oil subspace** via $\operatorname{im}(h(G)) = \mathcal{O}$ (`all_polar_forms_vanish_in_A = True`, `exact_oil_subspace_match = True`).
2. **Unbalanced Quotient-Ring MinRank Drop ($q=7, \ell=3, V=3, M=2, m=6, n=15 \to N=5$):** Mirroring all 12 official sets ($m > V$ while $m < v$), base-field $k=1$ differential $L_{\mathbb{F}_7}(\mathbf{o}) \in \mathbb{F}_7^{15 \times 6}$ exhibits **0 rank drop** (`6 -> 6`), whereas quotient-ring lifted $L_A(\mathbf{o}) \in A^{5 \times 6}$ drops cleanly **`5 -> 3 = V` (rank drop = 2)**, whose left kernel recovers the exact 2-dim $A$-oil space (`exact_oil_subspace_match = True`).
3. **100% Blind Unbalanced Recovery ($q=7, \ell=2, f=x^2-x-1, V=2, M=1, m=3$):** With zero access to the secret key, lifted reconciliation + MinRank verification recovers the exact secret oil line in `1,130` candidates (`exact_oil_subspace_match = True`).
4. **Char-2 Structural Collapse:** Block-symmetric $\Phi_W^f$ over $\mathbb{F}_2[x]/(x^3+x+1)$ yields `0` nonzero entries in $P + P^T$ and `0` nonzero diagonal-block entries even for upper-block forms (vs `31` nonzero diagonal entries over $\mathbb{F}_7$).

![NIST Round 3 QR-UOV 12-set security margins](figures/pqc_qruov_round3_security_margins.png)

---

## 4. Quantitative DFA & Side-Channel Fragility Audit: ML-DSA vs FN-DSA

### 4.1 FIPS 204 ML-DSA: Deterministic 1-Fault Collapse vs Hedged Mode Residual Fragility
- **Live Toy ML-DSA ($\mathbb{Z}_{8380417}[X]/(X^{32}+1)$, $k=\ell=3, \eta=2, \tau=8$):** By **Theorem 5**, deterministic signing reuses $\mathbf{y}$ across identical-message faults, yielding $\mathbf{s}_1 = (c - c')^{-1}(\mathbf{z} - \mathbf{z}')$ via exact negacyclic NTT inversion (**`5/5 = 100%` exact recovery of both $\mathbf{s}_1$ and $\mathbf{s}_2$ from ONE single fault**). Hedged signing (`rnd <- {0,1}^{256}`) decouples $\mathbf{y} \neq \mathbf{y}'$ and yields **`0/5 = 0%`** recovery.
- **Residual Hedged Vulnerabilities & VAS Blind Spot:**
  1. **RNG / SHAKE256 Zeroing:** 2 faults zeroing `rnd` + 1 signing fault collapse Hedged $\to$ Deterministic (`0.0` bits).
  2. **Partial-Nonce-Zeroing / Correction Faults:** Zeroing `14/17` MSBs of $\mathbf{y}$ collapses `ML-DSA-44` to `0.0` bits in **`8` faulted signatures**; zeroing `16/19` MSBs collapses `ML-DSA-87` to `0.0` bits in **`8` signatures** (and `14/19` MSBs collapses `ML-DSA-65` by `128` signatures).
  3. **Verify-After-Sign (VAS) vs Rejection-Abort SIFA:** Exact FIPS 204 rejection probabilities are **`76.5%`** (`ML-DSA-44`, `4.26` attempts/sig), **`80.4%`** (`ML-DSA-65`, `5.10` attempts/sig), and **`74.0%`** (`ML-DSA-87`, `3.85` attempts/sig). While VAS detects `100%` of corrupt-signature DFA, **VAS has `0%` detection against ineffective faults (SIFA)** targeting the abort predicate.

### 4.2 FIPS 206 FN-DSA (`Falcon-512` / `Falcon-1024`) `SamplerZ` Single-Trace Entropy Cliffs
Evaluating exact discrete Gaussian `SamplerZ` distributions across fractional centers $\mu \in [0, 1)$ at $\sigma_{\text{mid}} = 1.549$ (`FN-DSA-512`, $H(Z) = 2.679$ bits/leaf, $\text{Var}(Z) = 2.400$):

| Leakage Model | $H(Z \mid L)$ (bits) | $I(Z; L)$ (bits) | $\mathbb{E}[\operatorname{Var}(Z \mid L)]$ | Variance Collapse | FN-DSA-512 $N=1$ Bits | Traces to Full Break (512 / 1024) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0_ideal_ct` (Constant-time) | 2.679 | 0.000 | 2.400 | $1.00\times$ | **120.0b** | $\infty$ / $\infty$ |
| `L1_sign_zero` (Sign + zero bit) | 1.191 | 1.488 | 0.553 | $4.39\times$ | 108.8b | ~5,000 / ~5,000 |
| `L2_cdt_berexp_timing` (CDT/BerExp) | 0.676 | 2.003 | 1.966 | $1.27\times$ | 30.3b | ~100 / ~100 |
| **`L3_fp_exponent_hw` (Joint FP+Sign)** | **0.090** | **2.589** | **0.020** | **$124.95\times$** | **0.0b (CLIFF!)** | **1 / 1** |

- **Live CPU Toy FN-DSA Trapdoor Recovery ($\mathbb{Z}_{12289}[X]/(X^{32}+1)$, ZERO BKZ):** Observing only `L3` coarse signed-exponent buckets around `SamplerZ` outputs, regularized MAP regression recovers **`62.5%`** of secret NTRU trapdoor coefficients from **1 trace**, **`94.8%`** (`1/3` exact) from **2 traces**, and **`100.0%` exact trapdoor recovery (`3/3` seeds) from 3 traces**.

![ML-DSA DFA fragility and FN-DSA SamplerZ single-trace entropy cliffs](figures/pqc_mldsa_fndsa_physical_fragility.png)

---

## 5. Concrete Defensive Engineering Recommendations

1. **FIPS 203 `ML-KEM` KeyGen Hardening (Defending Keyber `2026/2766`):** Physical fault countermeasures MUST cover **one-time KeyGen**, not just Decaps. Re-deriving/verifying $\mathbf{t} - \mathbf{A}\mathbf{s} \stackrel{?}{=} \mathbf{e}$ (with norm check $\|\mathbf{e}\|_\infty \le \eta_1$ and redundant `SamplePolyCBD` comparison) prior to publishing `ek` eliminates Keyber single-fault poisoning at $< 15\%$ one-time KeyGen overhead.
2. **FIPS 203 `ML-KEM` Decaps Hardening (Defending Asiacrypt 2026 Soft-BP PCO):** Because Soft-BP tolerates oracle noise up to $\epsilon = 0.45$ (`5%` bias), first-order masking with leaky shares is insufficient; implementations require **shuffled + higher-order masked FO re-encryption** combined with ciphertext-uniqueness rate limiting and constant-time message comparison.
3. **NIST Round 3 `QR-UOV` Deployment Guidance:** Prefer the primary recommended **`q=127, l=3`** parameter sets (`qruov1q127L3`, `qruov3q127L3`, `qruov5q127L3`), which enjoy **`+8.8b` to `+12.2b`** concrete margins over Quotient-Ring Lifted Reconciliation while maintaining compact `200–392 B` signatures. If selecting compact-PK `qruov5q31L10` (`+3.54b`), consider bumping $V$ by $+2$ (`v = 1140`) for comfortable Cat V headroom.
4. **FIPS 204 `ML-DSA` & FIPS 206 `FN-DSA` Signing Hardening:** Always deploy **Hedged ML-DSA** with hardware-verified TRNG injection, dual-execution / redundant `ExpandMask` verification, AND **masked rejection-sampling abort checks** (closing the VAS-invisible SIFA channel). For **FN-DSA**, avoid unprotected IEEE-754 floating-point `SamplerZ` entirely on embedded targets; require constant-time integer/fixed-point masked `BaseSampler` + `BerExp` (or migrate high-exposure hardware signers to hedged masked `ML-DSA`).
