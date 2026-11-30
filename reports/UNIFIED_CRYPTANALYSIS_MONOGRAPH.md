# Unified SOTA Cryptanalysis Monograph: Weak Points of Existing & Emerging Cryptographic Standards (Waves 1–5 + Consolidated Multi-Branch Suite)

**Repository Branch:** `research/cryptoanalysis-advance` (`https://github.com/domainus/ai`)  
**Scope:** Strictly defensive/theoretical cryptanalysis, exact symbolic/numerical proofs, concrete security-margin recalibration, and synthetic toy-dimension empirical verification.  
**Consolidated Research Packages:**
- `research/lattice_cryptanalysis/` — Wave 1 Low-Memory Classical Lattice Sieving (Theorems 1–5, Exps 1–3)
- `research/standards_cryptanalysis/` — Waves 2–5 Standards Weak-Point Cryptanalysis (Theorems 6–16, Exps A–G)
- `research/code_isd_fmm/` — Consolidated Sibling Track: Code-Based ISD & Binary/Ternary LWE via FMM-Accelerated Hamming NNS (13 tests)
- `research/algebraic_lattice/` — Consolidated Sibling Track: Multi-Involution & Subfield Reductions Beyond HAWK (54 tests)

---

## 1. Master Weak-Point Atlas Across Deployed Cryptographic Standards

| Standard / Ecosystem | Deployed Configurations Audited | Primary Structural Weak Point Discovered | Concrete Impact (Post-Audit Hardened) | Module & Theorem |
| :--- | :--- | :--- | :--- | :--- |
| **Low-Memory SVP (Classical & Quantum)** | $M \in [M_4, M_2] = [0.1724, 0.2075]$ | Rank-1 1D Bipartite Antipodal 4-Merge ($\gamma_a = +1$) beats [CL23]/[HKL18] across entire interval; Quantum Grover-Batch beats [KMP+19] at $M_3$; exact geometric-update & unequal-cap barriers isolated vs [ECGH+25] (`0.2846`). | Classical: **`0.3131`** vs `0.324` at $M_3$, **`0.3704`** vs `0.3766` at $M_4$. Quantum: **`0.2902`** vs `0.3098` at $M_3$ (`-0.0196`); MNRS barrier proved (`0.3239` at $M_3$, `0.3235` at $M_4$). | Thms 1–5, 10A, 14 |
| **FHE Standards (`CKKS/BGV/BFV`)** | `HEStd-128`, `OpenFHE`, `Lattigo`, `SEAL`, `HElib` | De-clumped non-contiguous dual-hash 2-level Rep-Tree Ring-MITM (Classical & Quantum) + **Zero-Circularity linear extraction** from public Galois rotation keys `evk_rot_g` at inflated modulus $PQ$. | `HEStd-128`: **`106.0b`** cls (`118.7b` @ $2^{64}$ RAM), **`103.9b`** (`Q64/MAXDEPTH64`, `-33.6b` vs Q-u64), **`93.5b`** Q-Unb. `evk_rot_g` Q-sized `dnum=3`: **`79.0b`** @ $2^{64}$ RAM (`-50.6b`!). Live `6/6` recovery strictly from `evk_rot_5` (Exp D). | Thms 6, 7, 8, 10B, 11 |
| **TFHE / BinFHE & Threshold FHE** | `Zama TFHE-rs v1.0`, `OpenFHE BinFHE`, `t-CKKS/t-BFV` | Exact binary-secret coset centering (`Z^n - 1/2`, `-14` to `-17` BKZ $\beta$); `OpenFHE STD128 RGSW` at **`115.5b`** (`105.8b` d4f); wrap-free Threshold-FHE OLS share recovery at exact $\tau^* = 8\sigma_{\text{sm}}^2\ln(2N/\delta)/(N\mathrm{Var}(c_1))$. | `10`-bit smudging recovers full $N=32768$ share in **$2^{15.9} \approx 61\text{k}$** decryptions (`16b`: $2^{27.9}$); live Exp E confirms `0/6 -> 6/6` transition at $\tau^*$. | Thm 13, Exp E |
| **NIST FIPS 203 (`ML-KEM`)** | `ML-KEM-512/768/1024` | RAM-constrained lattice erosion (`ML-KEM-768` at $2^{112}$ RAM: `203.7b < 207b`; `ML-KEM-1024` at $2^{160}$ RAM: `264.3b < 272b`). **Strong DFR resilience** (`-2.88` to `-3.46` bits/+1% noise; conditional Bayes-exact boosting stays `>= 100.4b` even at $W=2^{80}$). | `$3.3\times\text{–}6.7\times$` gentler DFR cliff than HQC. | Wave 2, Thm 12B |
| **NIST FIPS 204 (`ML-DSA`)** | `ML-DSA-44/65/87` | $\ell_\infty$-MSIS bound is conservative, but **non-modular $z = y + cs_1$ over $\mathbb{Z}$** suffers total key recovery under partial nonce leakage (`10–12` bits/coeff). | Collapses to **`0` bits** in `215–3,431` signatures. | Wave 2 |
| **NIST FIPS 205 (`SLH-DSA`)** | All 12 `128/192/256 s/f` sets | Zero slack at $q_s=2^{64}$ on `256s/f` (`256.01b/255.91b`); brutal **`-7.75` to `-9.52` bits/doubling** post-cap cliff; theoretical $U=2^{30}$ multi-user degradation hits **`f` variants only** (`192f: 191.4b`, `256f: 250.3b`); single-fault WOTS+ DP collapses `128s/f` to **`29.64b`**. | `128f/192f` expose $3.14\times$ more fault-vulnerable hypertree layers ($d=22$ vs $7$). | Thm 12A |
| **NIST FIPS 206 (`FN-DSA`)** | `FN-DSA-512/1024` | Tightest lattice forgery SIS margin + 1D Antipodal 4-Merge RAM erosion (`-5.8b` to `-16.0b` vs [CL23]/[HKL18]). | KeyRec & Forgery SIS margins recalibrated under $2^{64}$–$2^{160}$ RAM. | Wave 2 |
| **Code-Based PQC (`HQC`, `BIKE`, `McEliece`)** | `HQC-128/192/256`, `BIKE-L1/L3/L5`, `McEliece` (5 sets) | **Zero RAM barrier** at $2^{64}$ bits (unlike lattices!). Symmetry dichotomy: BIKE KeyRec gets **full $r$** (`134.8b/197.4b/264.2b`), BIKE MsgRec & HQC get **$\sqrt{r}$**, McEliece gets **$1\times$** (`McEliece-460896` drops to **`177.7b`**, `-29.3b` vs AES-192!). Live Exp G shows **`94.25×` weak-key BGF DFR spike** on QC-MDPC (`1.0% -> 94.25%`). | HQC: `-9.5` to `-23.2` bits/+1% DFR cliff; BIKE: weak-key DFR spike; McEliece: `DFR = 0` (`8192128` at `+16.9b` margin). | Thms 9, 16, Exp G |
| **ZK-SNARK Hashes & Lattice SNARKs** | `Poseidon2` (`Plonky3/2`, `BN254`), `LaBRADOR`, `Greyhound`, `LatticeFold` | Legacy `Plonky3 BabyBear Poseidon2` ($R_P=13$) has **ZERO partial-round slack** ($t-2=14 > R_P=13$); `KoalaBear-P2` ($\alpha=3$) drops to **`46.4b`** sparse Wiedemann; fully-splitting NTT rings ($128 \mid (q-1)$) have Lyubashevsky–Seiler $R_{\text{inv}} < 1$ (`0.25` Goldilocks, `0.175` BabyBear). | Live Exp F verifies exact degree-1 collapse across 3 partial rounds over $\mathbb{F}_{257}$ (vs nominal $27$); live Toy LLL extracts a **weight-3 ternary zero-divisor** ($\|c\|_2 = \sqrt{3}, \|c\|_\infty = 1$) in $\mathbb{Z}_{257}[X]/(X^{16}+1)$! | Thm 15, Exp F |

---

## 2. Wave 5 Detailed Results (Theorems 13–16)

### 2.1 Theorem 13 (Wave 5A) — Deployed TFHE/BinFHE & Threshold-FHE Smudging Cliff
Implemented in [tfhe_and_threshold_fhe.py](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/standards_cryptanalysis/tfhe_and_threshold_fhe.py), results in [tfhe_and_threshold_fhe.json](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/results/tfhe_and_threshold_fhe.json):
- **Symbolic Proof:** $\mathrm{Var}(\mathrm{TUniform}(b)) = \frac{2^{2b+1} + 1}{6}$ (`b=0 -> 1/2`, `b=1 -> 3/2`), binary coset centering $s' = s - \frac{1}{2}\mathbf{1} \in \mathbb{Z}^n - \frac{1}{2}\mathbf{1}$ gives exact $+0.5$ bits/coord determinant gain (whereas naive doubling $u = 2s - 1 \pmod{2q}$ loses $2^{n/2}$), and exact OLS rounding half-width $t = 1/2$ yields $\tau^* = \frac{8\,\sigma_{\text{sm}}^2 \ln(2N/\delta)}{N\,\mathrm{Var}(c_1)}$.
- **Deployed TFHE-rs & OpenFHE BinFHE:** `TFHE-rs v1.0 LWE (n=879)` drops `409 -> 395` BKZ $\beta$ (`129.2b` Unb, `118.7b` d4f); `TFHE-rs v1.0 GLWE BSK (N=2048)` drops to `124.3b` (`114.1b` d4f); `OpenFHE BinFHE STD128 RGSW` sits at **`115.5b`** (`105.8b` d4f, `118.9b` at $2^{80}$ RAM).
- **Live Experiment E (N=64, wrap-free OLS):** Across $\sigma_{\text{sm}} \in \{4, 8, 16\}$, exact full-share recovery transitions sharply from `0/6–1/6` at $0.25\tau^*$ to `5/6` at $0.50\tau^*$ and **`6/6` (`100%`) at $1.00\tau^*$ and $1.50\tau^*$**.

### 2.2 Theorem 14 (Wave 5B) — Quantum Walk & Non-Materialized Barrier for 1D Antipodal 4-Merge
Implemented in [quantum_mnrs_4merge_walk.py](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/standards_cryptanalysis/quantum_mnrs_4merge_walk.py), results in [quantum_mnrs_4merge_walk.json](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/results/quantum_mnrs_4merge_walk.json):
- **Omitted-Update Fallacy Proof:** Setting $U = 1$ (ignoring spherical-cap NNS update costs) fabricates `0.246011 < 0.2563` ([BCS+23]) at $M_2$, proving geometric updates $U_{\text{LSF}}(r, \theta)$ and full Setup $S \ge M_{\text{LSF}}$ are mandatory.
- **Exact Barriers at $M_3 = 0.188722$:**
  - Product-Johnson MNRS 4-Merge with mandatory $U_{\text{LSF},1}, U_{\text{LSF},2}$ gives `0.323941` at $M_3$ (and improves Grover-Batch at $M_4$: `0.323529` vs `0.344359`, within `0.0057` of [KMP+19]'s `0.3178`).
  - SymPy-verified unequal antipodal outer caps $(c_1 > c_2)$ skipping $L_{34}(u)$ hit a hard **`0.297002`** lower bound even with oracle-optimistic $O(1)$ LSF lookup.
  - Thus [ECGH+25] (`0.2846`, two-level AA 3-sieve) remains undefeated at $M_3$, while Theorem 10A's symmetric Grover-Batch 1D Antipodal 4-Merge (`0.290235`, `-0.0196` vs [KMP+19]) is the optimal 1-level Grover-Batch 4-Merge.

### 2.3 Theorem 15 (Wave 5C) — Deployed Poseidon2 & Post-Quantum Lattice SNARKs
Implemented in [zk_poseidon_and_lattice_snarks.py](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/standards_cryptanalysis/zk_poseidon_and_lattice_snarks.py), results in [zk_poseidon_and_lattice_snarks.json](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/results/zk_poseidon_and_lattice_snarks.json):
- **Poseidon2:** Legacy `Plonky3 BabyBear` ($t=16, R_P=13$) has zero remaining partial rounds after $k = t - 2 = 14$ subspace skipping (`GB(2.0) = 37.0b`, `GB(2.8) = 52.0b`); hardened `R_P=20` raises this to `75.2b / 105.5b`; `KoalaBear-P2` ($\alpha=3, R_P=20$) remains tight (`46.4b / 65.1b`), whereas `Goldilocks-P2` (`113.6b / 159.4b`) and `BN254-Poseidon` (`337.0b / 473.0b`) sit comfortably above target.
- **Live Experiment F ($\mathbb{F}_{257}, t=4, \alpha=3$):** Exact nullspace direction `v = [0, 1, 255, 1]` holds all 3 partial-round S-box inputs constant across all 257 points, collapsing 2-round degree from `9` to **`1`** and 3-round degree from `27` to **`1`**.
- **Lattice SNARKs & Live Toy LLL Zero-Divisor:** `LaBRADOR` ($q \equiv 5 \pmod 8, k=2$) guarantees invertibility up to $R_{\text{inv}} = 46{,}341$, whereas fully-splitting Goldilocks (`0.250`) and BabyBear (`0.175`) fail Lyubashevsky–Seiler invertibility; exact integer LLL extracts a **weight-3 ternary zero-divisor** ($\|c\|_2 = 1.7321, \|c\|_\infty = 1$) in $\mathbb{Z}_{257}[X]/(X^{16}+1)$ vanishing at $\omega = 15$.

### 2.4 Theorem 16 (Wave 5D) — Code-Based PQC Head-to-Head (`BIKE` vs `Classic McEliece` vs `HQC`)
Implemented in [code_based_pqc_head_to_head.py](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/standards_cryptanalysis/code_based_pqc_head_to_head.py), results in [code_based_pqc_head_to_head.json](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/results/code_based_pqc_head_to_head.json):
- **BIKE Round 4:** Full-$r$ zero-syndrome KeyRec (`134.8b / 197.4b / 264.2b` at $2^{64}$ RAM) is strictly tighter than $\sqrt{r}$-DOOM MsgRec (`138.3b / 203.1b / 268.1b`) across all 3 levels.
- **Classic McEliece Round 4:** Non-QC Goppa decoding (`DFR = 0`) exposes `-29.3b` margin deficit on `mceliece460896` (`177.7b` at $2^{64}$ RAM, `176.1b` Unb) and `-20b` on `6688128/6960119`, while `mceliece8192128` holds `+16.9b` margin (`288.9b`).
- **Live Experiment G (QC-MDPC BGF Decoder, $r=131, d=7, t=5$):** Random normal keys (`mean max spectrum mu=2.3`) fail `4/400` (`DFR = 0.0100`) vs concentrated-spectrum Type-I weak keys (`mu=6.0`) failing `377/400` (`DFR = 0.9425`) — a **`94.25×` empirical weak-key DFR spike**.

---

## 3. Consolidated Sibling Research Tracks
- **Code-Based ISD & Binary/Ternary LWE via FMM-Accelerated Hamming NNS** (`research/code_isd_fmm/`, [code_isd_lwe_fmm_nns.md](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/reports/code_isd_lwe_fmm_nns.md), `tests/test_code_isd_fmm.py`): Proves exact finite-$d$ Krawtchouk spectral barrier & rectangular-MM gains for outer LSF + inner Valiant/KKK/Alman tensor-block FMM over $\mathbb{F}_2$ ISD and ternary LWE/Subset-Sum.
- **Algebraic Lattice Cryptanalysis Beyond HAWK** (`research/algebraic_lattice/`, [algebraic_lattice_cryptanalysis.md](/home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/reports/algebraic_lattice_cryptanalysis.md), `research/algebraic_lattice/test_*.py`): Generalizes multi-involution cocycle reductions across composite/power-of-two cyclotomic fields and proves exact gauge barriers and MSIS soundness bounds (`54` passing tests).
- **Active Autonomous Sibling Threads:**
  - `research/multivariate-uov-mayo-snova`: Structural Wedge/MinRank/Oil-Subspace cryptanalysis of NIST UOV, MAYO, and SNOVA (finalizing full 11-set Round 2 SNOVA sweep).
  - `research/zk-algebraic-cryptanalysis`: Newly launched dedicated thread for live finite-field F4/Macaulay-matrix algebraic cryptanalysis of Poseidon2, KoalaBear, Rescue-Prime, Tip5, Anemoi, and Lattice-Folding NTT soundness.
